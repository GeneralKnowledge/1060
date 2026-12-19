import type { NextConfig } from "next";

// Static export: the site is plain files built from the newsroom's published JSON
// (content/api), so it keeps working when the newsroom is offline.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  poweredByHeader: false
};

export default nextConfig;
