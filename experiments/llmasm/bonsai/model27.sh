# Default 27B GGUF for the laptop scripts (sourced). Since 2026-12-15 (thread "Modernise Bonsai with Qwen4 ideas",
# user's choice after M0): Ternary Bonsai 2.5 27B (Qwen3.8 base) when it is downloaded, else Bonsai 2 27B.
# Back to Bonsai 2 for one run:  BONSAI_27B=$HOME/1060/models/Ternary-Bonsai-2-27B-PTQ1_0.gguf <script>
# Scripts that use the grafted Qwen3.5 MTP layer stay on Bonsai 2 (the graft belongs to Bonsai 2's base model).
default_27b() {
  if [ -n "$BONSAI_27B" ]; then echo "$BONSAI_27B"; return; fi
  local b25=$HOME/1060/models/bonsai25/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
  if [ -f "$b25" ]; then echo "$b25"; return; fi
  ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i -e mtp -e repack | head -1
}
bonsai2_27b() { ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i -e mtp -e repack | grep -v 2\\.5 | head -1; }
