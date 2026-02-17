module.exports = {
  apps: [
    {
      name: "cheekoclaw-bridge",
      script: "/usr/bin/python3",
      args: "-m bridge",
      cwd: "/root/cheekoclaw_bridge",
      interpreter: "none",
      autorestart: true,
      watch: false,
      max_memory_restart: "500M",
      env: {
        BRIDGE_HOST: "0.0.0.0",
        BRIDGE_PORT: "8081",
      },
    },
  ],
};
