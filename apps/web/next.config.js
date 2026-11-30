/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // The dev server is reached through both localhost and 127.0.0.1.
  allowedDevOrigins: ['localhost', '127.0.0.1'],
  async rewrites() {
    const api = (process.env.API_BASE_URL || 'http://127.0.0.1:8000').trim();
    return [
      // The whole API is proxied through the Next server so the browser
      // only ever talks to a single origin. That removes the CORS
      // dependency and lets the deployment move the backend without
      // rebuilding the front end.
      { source: '/api/upload', destination: `${api}/upload` },
      { source: '/api/upload/:path*', destination: `${api}/upload/:path*` },
      { source: '/api/system/:path*', destination: `${api}/system/:path*` },
      { source: '/api/enterprise/:path*', destination: `${api}/enterprise/:path*` },
      { source: '/api/health', destination: `${api}/health` },
      { source: '/api/models', destination: `${api}/models` },
      { source: '/api/analysis/:path*', destination: `${api}/analysis/:path*` },
      { source: '/api/report/:path*', destination: `${api}/report/:path*` },
      { source: '/api/artifacts/:path*', destination: `${api}/artifacts/:path*` },
      { source: '/artifacts/:path*', destination: `${api}/artifacts/:path*` },
      { source: '/report/:path*', destination: `${api}/report/:path*` },
      // WebSocket upgrade for the agent event stream.
      { source: '/analysis/:path*', destination: `${api}/analysis/:path*` },
    ];
  },
};

module.exports = nextConfig;
