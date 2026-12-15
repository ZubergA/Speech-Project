class SessionCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packetSize = 2048;
    this.buffer = new Float32Array(this.packetSize);
    this.used = 0;
    this.capturing = false;
    this.port.onmessage = ({ data }) => {
      if (data === "start") {
        this.capturing = true;
      } else if (data === "stop") {
        this.capturing = false;
        this.flushPacket();
        this.port.postMessage("stopped");
      }
    };
  }

  flushPacket() {
    if (!this.used) return;
    const packet = this.used === this.buffer.length
      ? this.buffer
      : this.buffer.slice(0, this.used);
    this.port.postMessage(packet.buffer, [packet.buffer]);
    this.buffer = new Float32Array(this.packetSize);
    this.used = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (this.capturing && channel) {
      for (let i = 0; i < channel.length; i++) {
        this.buffer[this.used++] = channel[i];
        if (this.used === this.buffer.length) {
          this.flushPacket();
        }
      }
    }
    return true;
  }
}

registerProcessor("session-capture", SessionCapture);
