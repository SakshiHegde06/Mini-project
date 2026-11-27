export const CANVAS_SIZE = 600;

/**
 * Draws an image centered and scaled to cover a square 600x600 canvas.
 */
export function drawImageCover(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  size: number = CANVAS_SIZE,
): void {
  ctx.clearRect(0, 0, size, size);
  const ratio = Math.max(size / img.width, size / img.height);
  const width = img.width * ratio;
  const height = img.height * ratio;
  ctx.drawImage(img, (size - width) / 2, (size - height) / 2, width, height);
}

/**
 * Generates a synthetic ultra-widefield (UWF) fundus photograph on the canvas.
 */
export function drawSampleFundus(
  ctx: CanvasRenderingContext2D,
  size: number = CANVAS_SIZE,
): void {
  ctx.clearRect(0, 0, size, size);

  const bgGradient = ctx.createRadialGradient(300, 300, 20, 300, 300, 300);
  bgGradient.addColorStop(0, '#e9953f');
  bgGradient.addColorStop(0.7, '#c9622a');
  bgGradient.addColorStop(1, '#6e2812');
  ctx.fillStyle = bgGradient;
  ctx.fillRect(0, 0, size, size);
  ctx.lineCap = 'round';

  for (let i = 0; i < 16; i += 1) {
    const angle = (i / 16) * Math.PI * 2 + 0.3;
    const curveOffset = Math.sin(i * 2.1) * 40;
    ctx.strokeStyle = `rgba(110,18,14,${0.55 + (i % 3) * 0.12})`;
    ctx.lineWidth = 3 + (i % 4);
    ctx.beginPath();
    ctx.moveTo(430, 290);
    ctx.quadraticCurveTo(
      430 + Math.cos(angle) * 120,
      290 + Math.sin(angle) * 120 + curveOffset,
      430 + Math.cos(angle) * 300,
      290 + Math.sin(angle) * 300,
    );
    ctx.stroke();
  }

  const opticDisc = ctx.createRadialGradient(430, 290, 2, 430, 290, 42);
  opticDisc.addColorStop(0, '#fff0b8');
  opticDisc.addColorStop(1, 'rgba(240,190,90,0)');
  ctx.fillStyle = opticDisc;
  ctx.beginPath();
  ctx.arc(430, 290, 42, 0, Math.PI * 2);
  ctx.fill();

  const macula = ctx.createRadialGradient(265, 305, 2, 265, 305, 50);
  macula.addColorStop(0, 'rgba(90,25,10,.75)');
  macula.addColorStop(1, 'rgba(90,25,10,0)');
  ctx.fillStyle = macula;
  ctx.beginPath();
  ctx.arc(265, 305, 50, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = 'rgba(255,235,150,.85)';
  const exudates: ReadonlyArray<readonly [number, number, number]> = [
    [225, 270, 4],
    [240, 340, 5],
    [300, 350, 3],
    [210, 310, 4],
    [285, 265, 3],
  ];
  exudates.forEach(([x, y, radius]) => {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  });
}

/**
 * Draws a real Grad-CAM RGBA PNG data URL from the backend onto a square canvas,
 * aligning its crop region with `drawImageCover` when the source image is non-square.
 */
export function drawGradCamDataUrl(
  ctx: CanvasRenderingContext2D,
  dataUrl: string,
  sourceDimensions?: { width: number; height: number } | null,
  size: number = CANVAS_SIZE,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const camImg = new Image();
    camImg.onload = () => {
      ctx.clearRect(0, 0, size, size);
      if (sourceDimensions && sourceDimensions.width > 0 && sourceDimensions.height > 0) {
        const ratio = Math.max(size / sourceDimensions.width, size / sourceDimensions.height);
        const visibleFracW = Math.min(1, size / (sourceDimensions.width * ratio));
        const visibleFracH = Math.min(1, size / (sourceDimensions.height * ratio));
        const sx = ((1 - visibleFracW) / 2) * camImg.width;
        const sy = ((1 - visibleFracH) / 2) * camImg.height;
        const sw = visibleFracW * camImg.width;
        const sh = visibleFracH * camImg.height;
        ctx.drawImage(camImg, sx, sy, sw, sh, 0, 0, size, size);
      } else {
        ctx.drawImage(camImg, 0, 0, size, size);
      }
      resolve();
    };
    camImg.onerror = () => reject(new Error('Failed to decode Grad-CAM heatmap image.'));
    camImg.src = dataUrl;
  });
}

/**
 * Renders a simulated Grad-CAM overlay (used ONLY in Demo Simulation mode).
 */
export function drawSimulatedDemoHeatmap(
  ctx: CanvasRenderingContext2D,
  isReferable: boolean,
  size: number = CANVAS_SIZE,
): void {
  ctx.clearRect(0, 0, size, size);
  const hotspots: ReadonlyArray<readonly [number, number, number, number]> = isReferable
    ? [
        [265, 305, 120, 1],
        [330, 345, 65, 0.6],
        [220, 262, 55, 0.5],
      ]
    : [[430, 290, 80, 0.4]];

  hotspots.forEach(([px, py, radius, alpha]) => {
    const gradient = ctx.createRadialGradient(px, py, 0, px, py, radius);
    gradient.addColorStop(0, `rgba(224,50,31,${0.95 * alpha})`);
    gradient.addColorStop(0.5, `rgba(242,208,58,${0.65 * alpha})`);
    gradient.addColorStop(1, 'rgba(42,111,219,0)');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, size, size);
  });
}

