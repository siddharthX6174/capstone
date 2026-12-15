import isTypedArray from 'lodash/isTypedArray';
import reverse from 'lodash/reverse';
import sortBy from 'lodash/sortBy';
import take from 'lodash/take';
import ndarray from 'ndarray';
import ops from 'ndarray-ops';
import { food101Classes } from './food101';

/**
 * Return top-K Food-101 predictions sorted by descending probability.
 */
export function food101topK(classProbabilities, k = 5) {
  if (!classProbabilities || classProbabilities.length === 0) {
    return [];
  }

  const probs = isTypedArray(classProbabilities)
    ? Array.prototype.slice.call(classProbabilities)
    : Array.from(classProbabilities);

  const sorted = reverse(
    sortBy(
      probs.map((prob, index) => [prob, index]),
      (probIndex) => probIndex[0]
    )
  );

  return take(sorted, k).map((probIndex) => {
    const classId = probIndex[1];
    const rawName = food101Classes[classId] || `class_${classId}`;
    return {
      id: classId,
      name: rawName.replace(/_/g, ' '),
      probability: probIndex[0],
    };
  });
}

/**
 * Normalize RGBA ImageData from a 299x299 canvas to InceptionV3 [-1, 1] RGB Float32Array.
 */
export function preprocessCanvasImageData(imageData) {
  const { data, width, height } = imageData;
  const dataTensor = ndarray(new Float32Array(data), [height, width, 4]);
  const dataProcessedTensor = ndarray(new Float32Array(width * height * 3), [
    height,
    width,
    3,
  ]);

  ops.divseq(dataTensor, 255);
  ops.subseq(dataTensor, 0.5);
  ops.mulseq(dataTensor, 2);

  ops.assign(dataProcessedTensor.pick(null, null, 0), dataTensor.pick(null, null, 0));
  ops.assign(dataProcessedTensor.pick(null, null, 1), dataTensor.pick(null, null, 1));
  ops.assign(dataProcessedTensor.pick(null, null, 2), dataTensor.pick(null, null, 2));

  return dataProcessedTensor.data;
}

/**
 * Draw an image onto a square canvas using center-cropped cover scaling.
 */
export function drawImageCoverToCanvas(img, canvas, size = 299) {
  const ctx = canvas.getContext('2d');
  const imgWidth = img.naturalWidth || img.width;
  const imgHeight = img.naturalHeight || img.height;

  if (!imgWidth || !imgHeight) {
    throw new Error('Loaded image has zero dimensions.');
  }

  const minSide = Math.min(imgWidth, imgHeight);
  const sx = (imgWidth - minSide) / 2;
  const sy = (imgHeight - minSide) / 2;

  ctx.clearRect(0, 0, size, size);
  ctx.drawImage(img, sx, sy, minSide, minSide, 0, 0, size, size);
}
