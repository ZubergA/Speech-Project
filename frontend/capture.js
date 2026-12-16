// Mengambil audio mikrofon dan mengirimnya per 100 ms.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.size = Math.round(sampleRate / 10);
    this.buffer = new Float32Array(this.size);
    this.used = 0;
    this.on = false;
    this.port.onmessage = ({ data }) => {
      this.on = data === "start";
      if (data === "stop") {
        this.flush();
        this.port.postMessage("stopped");
      }
    };
  }
  flush() {
    if (!this.used) return;
    const packet = this.buffer.slice(0, this.used);
    this.port.postMessage(packet.buffer, [packet.buffer]);
    this.used = 0;
  }
  process(inputs) {
    const channel = inputs[0][0];
    if (this.on && channel) {
      for (const sample of channel) {
        this.buffer[this.used++] = sample;
        if (this.used === this.size) this.flush();
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
