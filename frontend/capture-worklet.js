class SessionCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packetSize = Math.round(sampleRate / 10);
    this.buffer = new Float32Array(this.packetSize);
    this.used = 0;
    this.capturing = false;
    this.port.onmessage = ({ data }) => {
      if (data === "start") this.capturing = true;
      if (data === "stop") {
        this.capturing = false;
        this.sendPacket();
        this.port.postMessage("stopped");
      }
    };
  }

  sendPacket() {
    if (!this.used) return;
    const packet = this.used === this.buffer.length ? this.buffer : this.buffer.slice(0, this.used);
    this.port.postMessage(packet.buffer, [packet.buffer]);
    this.buffer = new Float32Array(this.packetSize);
    this.used = 0;
  }

  process(inputs) {
    const channel = inputs[0][0];
    if (this.capturing && channel) {
      for (const sample of channel) {
        this.buffer[this.used++] = sample;
        if (this.used === this.buffer.length) this.sendPacket();
      }
    }
    return true;
  }
}

registerProcessor("session-capture", SessionCapture);
