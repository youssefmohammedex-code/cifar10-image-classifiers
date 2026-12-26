// Runs the network in a background thread, so the page stays smooth while a photo is moved.
import { Network, shrink } from "./network.js";

let network;

onmessage = ({ data }) => {
  if (data.model) {
    network = new Network(data.model, data.info);
    return;
  }
  const pixels = shrink(new Uint8ClampedArray(data.photo), data.side);
  // Until the model has arrived, the pixels alone
  postMessage({ id: data.id, pixels, ...network?.run(pixels) });
};
