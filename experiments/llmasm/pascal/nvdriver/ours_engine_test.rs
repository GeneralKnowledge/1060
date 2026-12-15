
/// Our no-CUDA engine's init sequence (1060 repo, experiments/llmasm/pascal/nvp.h,
/// nvp_init + gpu_alloc + map_obj) replayed byte for byte through the control node on a
/// GTX 1060 Max-Q (GP106, 10de:1c20, 1028:0886). Two layouts: 550.163.01 (what nvp.h
/// sends today) and 580 (kaggle/nvt.h sizes). Added only in a scratch checkout.
mod ours_engine {
    use super::*;

    const ESC_ALLOC: u32 = 0x2b;
    const ESC_CONTROL: u32 = 0x2a;
    const ESC_MAP_MEMORY: u32 = 0x4e;
    const ESC_MAP_DMA: u32 = 0x57;

    fn put64(b: &mut [u8], o: usize, v: u64) {
        b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }

    // MAP_MEMORY_DMA runs with `NoEngine` by default: the harness's RecordingEngine answers
    // NOT_SUPPORTED for every VRAM page-table write, on the V100 too, so with it every VRAM
    // map fails whatever the caller sends (OURS_RECORDING_ENGINE_DMA=1 shows that).
    struct Run {
        w: World,
        abi580: bool,
        tail: u8,
        h_root: u32,
        h_device: u32,
        log: Vec<String>,
        fails: usize,
        no_engine_dma: bool,
    }

    impl Run {
        fn note(&mut self, step: &str, rc: i32, status: u32) {
            let ok = rc == 0 && status == 0;
            if !ok {
                self.fails += 1;
            }
            self.log.push(format!(
                "{:<44} ioctl rc {:>3}  RM status {:#06x}  {}",
                step,
                rc,
                status,
                if ok { "OK" } else { "FAIL" }
            ));
        }
        /// NVOS21 alloc (0x20-byte escape block, as nvp.h's rm_alloc sends it).
        /// `params` is our struct; `kernel_len` extra bytes past it model what follows on
        /// the caller's stack when the kernel copies more than we wrote.
        fn alloc(&mut self, step: &str, parent: u32, class: u32, params: &[u8]) -> u32 {
            let mut top = [0u8; 0x20];
            put(&mut top, 0, self.h_root);
            put(&mut top, 4, parent);
            put(&mut top, 12, class);
            if !params.is_empty() {
                put64(&mut top, 16, 0x1000);
                put(&mut top, 24, params.len() as u32);
            }
            let mut p = params.to_vec();
            p.resize(params.len() + 64, self.tail);
            let who = self.w.who;
            let (rc, top, _) = self.w.call(&who, ESC_ALLOC, true, &top, &p, &mut []);
            let status = word(&top, 28);
            self.note(step, rc, status);
            if rc == 0 && status == 0 { word(&top, 8) } else { 0 }
        }
        fn control(&mut self, step: &str, object: u32, cmd: u32, params: &[u8]) -> (u32, Vec<u8>) {
            let mut top = [0u8; 0x20];
            put(&mut top, 0, self.h_root);
            put(&mut top, 4, object);
            put(&mut top, 8, cmd);
            put64(&mut top, 16, 0x1000);
            put(&mut top, 24, params.len() as u32);
            let who = self.w.who;
            let (rc, top, out) = self.w.call(&who, ESC_CONTROL, true, &top, params, &mut []);
            let status = word(&top, 28);
            self.note(step, rc, status);
            (if rc == 0 { status } else { u32::MAX }, out)
        }
        fn map_memory(&mut self, step: &str, h_mem: u32, length: u64, flags: u32) -> u32 {
            let mut m = [0u8; 56];
            put(&mut m, 0, self.h_root);
            put(&mut m, 4, self.h_device);
            put(&mut m, 8, h_mem);
            put64(&mut m, 24, length);
            put(&mut m, 44, flags);
            put(&mut m, 48, 17);
            let who = self.w.who;
            let (rc, top, _) = self.w.call(&who, ESC_MAP_MEMORY, true, &m, &[], &mut []);
            let status = word(&top, 40);
            self.note(step, rc, status);
            status
        }
        fn map_dma(&mut self, step: &str, h_virt: u32, h_mem: u32, size: u64, va: u64) { self.map_dma_f(step, h_virt, h_mem, size, va, 0x8110) }
        fn map_dma_f(&mut self, step: &str, h_virt: u32, h_mem: u32, size: u64, va: u64, flags: u32) {
            let mut d = vec![0u8; if self.abi580 { 64 } else { 56 }];
            put(&mut d, 0, self.h_root);
            put(&mut d, 4, self.h_device);
            put(&mut d, 8, h_virt);
            put(&mut d, 12, h_mem);
            put64(&mut d, 24, size);
            put(&mut d, 32, flags);
            let (va_off, st_off) = if self.abi580 { (48, 56) } else { (40, 48) };
            put64(&mut d, va_off, va);
            let who = self.w.who;
            let (rc, top) = if self.no_engine_dma {
                let call = Call { caller: who, escape: ESC_MAP_DMA, control_node: true };
                let mut top = d.clone();
                let mut writes = UserWrites::default();
                let mut os = TestOs::default();
                let rc = match self.w.node.prepare(&call, &mut top) {
                    Step::Finish(r) => r,
                    Step::Copy { .. } => self.w.node.execute_full(&mut os, &mut crate::rmapi::channel::NoEngine, &call, &mut top, &mut [], &mut [], &mut writes),
                };
                (rc, top)
            } else {
                let (rc, top, _) = self.w.call(&who, ESC_MAP_DMA, true, &d, &[], &mut []);
                (rc, top)
            };
            let status = if top.len() > st_off { word(&top, st_off) } else { 0 };
            self.note(step, rc, status);
        }
        /// gpu_alloc's NV01_MEMORY_LOCAL_USER / NV01_MEMORY_SYSTEM request (MEMALLOC, 128 B).
        fn mem(&mut self, step: &str, size: u64, sysmem: bool, contig: bool) -> u32 {
            let page: u64 = if !sysmem && size >= (8 << 20) { 2 << 20 } else { 0x1000 };
            let mut m = [0u8; 128];
            put(&mut m, 0, self.h_root);
            if sysmem {
                put(&mut m, 4, 13);
                put(&mut m, 8, 0xc101);
                put(&mut m, 24, 0x1a00_0000);
                put(&mut m, 28, 0x9);
            } else {
                put(&mut m, 8, 0x1c101);
                put(&mut m, 24, if page == 0x1000 { if contig { 0x1000_0000 } else { 0x1800_0000 } } else { 0x1980_0000 });
                put(&mut m, 28, if page == 0x1000 { 0x5 } else { 0x0010_0005 });
            }
            put64(&mut m, 64, size);
            put64(&mut m, 72, page);
            put64(&mut m, 88, size - 1);
            let dev = self.h_device;
            self.alloc(step, dev, if sysmem { 0x3e } else { 0x40 }, &m)
        }
    }

    fn gp106_world() -> World {
        let mut w = World::bare();
        let mut facts = GpuFacts::new(0x1360_00a1, 0x1c20_10de, 0x0886_1028, 0xa1);
        facts.video = Some(VideoRegion { base: 0, last: 0x1_7fff_ffff });
        w.node.gpus.set_facts(GPU, facts).unwrap();
        w
    }

    fn run(abi580: bool, tail: u8, sched_len: usize) -> (usize, Vec<String>) { run_on(gp106_world(), abi580, tail, sched_len) }
    fn run_on(w: World, abi580: bool, tail: u8, sched_len: usize) -> (usize, Vec<String>) {
        let (fails, log, _) = run_session(w, abi580, tail, sched_len, None);
        (fails, log)
    }
    /// One engine session. With `owner`, a fresh root client is allocated for that file
    /// owner (a new process), and the World is returned for the next session.
    fn run_session(
        w: World,
        abi580: bool,
        tail: u8,
        sched_len: usize,
        owner: Option<u64>,
    ) -> (usize, Vec<String>, World) {
        let mut r = Run { w, abi580, tail, h_root: 0, h_device: 0, log: vec![], fails: 0, no_engine_dma: std::env::var("OURS_RECORDING_ENGINE_DMA").is_err() };
        // NV_ESC_CHECK_VERSION_STR with the version nvp.h reads from /proc.
        for ver in [&b"550.163.01"[..], &b"580.178.04"[..]] {
            let mut v = [0u8; 72];
            v[8..8 + ver.len()].copy_from_slice(ver);
            let who = r.w.who;
            let (rc, out, _) = r.w.call(&who, 0xd2, true, &v, &[], &mut []);
            r.log.push(format!(
                "CHECK_VERSION_STR {:<26} ioctl rc {:>3}  reply {} (1 = recognised)",
                String::from_utf8_lossy(ver), rc, word(&out, 4)
            ));
        }
        r.h_root = match owner {
            Some(o) => {
                let h = r.w.root(o);
                r.w.client = h;
                r.w.who = Caller { owner: o, ..r.w.who };
                h
            }
            None => r.w.client, // NV01_ROOT_CLIENT (World::bare allocated it the same way)
        };
        // CARD_INFO -> gpu_id
        let who = r.w.who;
        let (rc, ci, _) = r.w.call(&who, 0xc8, true, &vec![0u8; 72 * 64], &[], &mut []);
        let gpu_id = word(&ci, 16);
        r.log.push(format!("CARD_INFO                                    ioctl rc {:>3}  gpu_id {gpu_id:#x} device {:#06x}", rc, u16::from_le_bytes([ci[14], ci[15]])));
        let mut id = [0u8; 32];
        put(&mut id, 0, gpu_id);
        let root = r.h_root;
        let (_, id) = r.control("0x205 GET_ID_INFO_V2", root, 0x205, &id);
        let mut dp = [0u8; 56];
        put(&mut dp, 0, word(&id, 8));
        put(&mut dp, 4, root);
        r.h_device = r.alloc("NV01_DEVICE_0 (0x80)", root, 0x80, &dp);
        let dev = r.h_device;
        let h_sub = r.alloc("NV20_SUBDEVICE_0 (0x2080)", dev, 0x2080, &[0u8; 4]);
        let mut mv = [0u8; 24];
        put64(&mut mv, 8, 0x0001_ffff_ffff_ffff);
        let h_virt = r.alloc("NV01_MEMORY_VIRTUAL (0x70)", dev, 0x70, &mv);
        let mut vs = vec![0u8; if abi580 { 56 } else { 48 }];
        put(&mut vs, 4, 0x48);
        put64(&mut vs, 8, 0x0001_ffff_fb00_0000);
        put64(&mut vs, 40, 0x1000);
        let h_vas = r.alloc("FERMI_VASPACE_A (0x90f1)", dev, 0x90f1, &vs);
        let mut gi = vec![0u8; 268];
        put(&mut gi, 4, 2);
        put(&mut gi, 8, 16);
        r.control("0x2080014a GET_GID_INFO", h_sub, 0x2080_014a, &gi);
        // What UVM_REGISTER_GPU_VASPACE does for RM (as replay_tests models it).
        let _ = r.w.node.classes.set_page_directory(root, h_vas, Some(DIRECTORY));
        let mut cg = [0u8; 20];
        put(&mut cg, 8, h_vas);
        put(&mut cg, 12, 1);
        let h_grp = r.alloc("KEPLER_CHANNEL_GROUP_A (0xa06c)", dev, 0xa06c, &cg);
        let h_fifo_mem = r.mem("GPFIFO ring: VRAM 1 MiB (0x40)", 1 << 20, false, true);
        r.map_memory("  RM_MAP_MEMORY ring (BAR1, WC)", h_fifo_mem, 1 << 20, 0x0100_0000);
        let gpfifo = 0x10_0000_0000u64;
        r.map_dma("  RM_MAP_MEMORY_DMA ring", h_virt, h_fifo_mem, 1 << 20, gpfifo);
        let h_notifier = r.mem("error notifier: sysmem 4 MiB (0x3e)", 4 << 20, true, false);
        r.map_dma("  RM_MAP_MEMORY_DMA notifier", h_virt, h_notifier, 4 << 20, 0x20_0000_0000);
        let mut ch = vec![0u8; if abi580 { 368 } else { 360 }];
        put(&mut ch, 0, h_notifier);
        put(&mut ch, 4, h_fifo_mem);
        put64(&mut ch, 8, gpfifo);
        put(&mut ch, 16, 0x10000);
        put(&mut ch, 128, 1);
        let mut h_chan = r.alloc("PASCAL_CHANNEL_GPFIFO_A (0xc06f)", h_grp, 0xc06f, &ch);
        if h_chan == 0 {
            put(&mut ch, 28, h_vas);
            h_chan = r.alloc("  retry with hVASpace", h_grp, 0xc06f, &ch);
        }
        r.control("0x20801701 MC_GET_ARCH_INFO", h_sub, 0x2080_1701, &[0u8; 16]);
        let mut h_comp = r.alloc("PASCAL_COMPUTE_B (0xc1c0)", h_chan, 0xc1c0, &[]);
        if h_comp == 0 {
            h_comp = r.alloc("  PASCAL_COMPUTE_A (0xc0c0)", h_chan, 0xc0c0, &[]);
        }
        let _ = h_comp;
        // What UVM_REGISTER_CHANNEL (which nvp.h calls before scheduling) does for RM.
        if std::env::var("OURS_NO_UVM_CH").is_err() {
            r.w.node.classes.channels.set_context_bound(root, h_chan, true);
            r.log.push(String::from("(UVM_REGISTER_CHANNEL effect applied: channel context-bound)"));
        }
        let mut sched = vec![0u8; sched_len];
        sched[0] = 1;
        r.control(&format!("0xa06c0101 GPFIFO_SCHEDULE ({sched_len} B)"), h_grp, 0xa06c_0101, &sched);
        r.map_memory("RM_MAP_MEMORY channel -> USERD (0x200)", h_chan, 0x200, 0);
        // What did the channel record from the bytes past our 360-byte struct?
        if let Some(c) = r.w.node.classes.channels.channel(root, h_chan) {
            r.log.push(format!("  channel id {} userd {:#x} pascal_bar1_userd {}", c.id, c.userd, c.pascal_bar1_userd));
        }
        r.log.push(format!("engine log: {} entries; last: {:?}", r.w.engine.log.len(), r.w.engine.log.iter().rev().take(4).collect::<Vec<_>>()));
        (r.fails, r.log, r.w)
    }

    #[test]
    fn ours_engine_sequence_on_v100_control() {
        let (fails, log) = run_on(World::bare(), true, 0, 3);
        std::println!("\n=== CONTROL: 580 layout on the harness's V100: {fails} failing steps ===");
        for line in log { std::println!("{line}"); }
    }
    /// Repeated engine start-ups: each session is a new process (new file owner) that runs
    /// the whole 580-layout sequence, then exits; process exit is the file close, which frees
    /// every client that file owns (`close_owner`). Checks every session passes and that
    /// clients, resources and channels return to the starting count.
    #[test]
    fn ours_engine_repeated_sessions_on_gp106() {
        let mut w = gp106_world();
        let base = (w.node.server.client_count(), w.node.server.resource_count());
        std::println!("\n=== REPEAT: 580 layout, 10 sessions on one GP106 node ===");
        for i in 0..10u64 {
            let owner = 0x2000 + i;
            let (fails, _log, mut w2) = run_session(w, true, 0, 3, Some(owner));
            let during = (w2.node.server.client_count(), w2.node.server.resource_count());
            let mut engine = core::mem::take(&mut w2.engine);
            let freed = w2.node.close_full(&mut w2.os, &mut engine, owner);
            w2.engine = engine;
            let after = (w2.node.server.client_count(), w2.node.server.resource_count());
            std::println!(
                "session {i}: {fails} failing steps; clients/resources during {:?}, after exit {:?} (start {:?}), closed {freed}",
                during, after, base
            );
            assert_eq!(fails, 0, "session {i}");
            assert_eq!(after, base, "session {i} leaked");
            w = w2;
        }
    }

    #[test]
    fn ours_engine_sequence_on_gp106() {
        for (label, abi580, tail, sched) in [
            ("550 layout as nvp.h sends it, stack past structs = 0", false, 0u8, 2usize),
            ("550 layout, stack past structs = 0xAA", false, 0xaa, 2),
            ("580 layout (nvt.h sizes)", true, 0, 3),
        ] {
            let _ = ();
            let (fails, log) = run(abi580, tail, sched);
            std::println!("\n=== {label}: {fails} failing steps ===");
            for line in log {
                std::println!("{line}");
            }
        }
    }
}
