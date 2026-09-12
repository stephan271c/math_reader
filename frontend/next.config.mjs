/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  experimental: {
    // HMR must not restore stale pipeline status from server-side fetches.
    serverComponentsHmrCache: false,
    optimizePackageImports: ["lucide-react"],
  },
};

export default nextConfig;
