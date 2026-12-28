# docker build -t bench-whisper scripts/speech/whisper
FROM nvidia/cuda:13.0.3-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 xz-utils ca-certificates && rm -rf /var/lib/apt/lists/* \
 && curl -sSfL https://nodejs.org/dist/v22.12.0/node-v22.12.0-linux-x64.tar.xz | tar -xJ -C /opt \
 && for b in node npm npx; do ln -s /opt/node-v22.12.0-linux-x64/bin/$b /usr/local/bin/$b; done
WORKDIR /app
COPY package.json /app/
RUN npm install --no-audit --no-fund && npm install -g bare@1 --no-audit --no-fund \
 && ln -sf /opt/node-v22.12.0-linux-x64/bin/bare /usr/local/bin/bare && bare -v
COPY server.js /app/
USER 65534
ENTRYPOINT ["bare", "/app/server.js"]
