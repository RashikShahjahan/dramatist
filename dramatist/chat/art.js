// Project four parametric surfaces as fine, luminous strands of points.
const {sin, cos, PI} = Math;
const tau = 2 * PI;

function sphere(u, v) {
  const lat = (v - PI) / 2;
  const r = 81 + 3 * sin(u * 3 + v * 4) * cos(lat);
  const a = lat + .25 * sin(2 * u + 4 * lat) * cos(lat);
  return [r * cos(a) * cos(u), r * sin(a), r * cos(a) * sin(u)];
}

function ribbon(u, v) {
  const a = 1.5 * u;
  const x = 41 * cos(v), y = 19 * sin(v);
  const r = 63 + x * cos(a) - y * sin(a);
  return [r * cos(u), r * sin(u), x * sin(a) + y * cos(a) + 13 * sin(3 * u)];
}

function knot(u, v) {
  const r = 55 + 26 * cos(3 * u) + 19 * cos(v);
  return [r * cos(2 * u), r * sin(2 * u), 36 * sin(3 * u) + 20 * sin(v)];
}

function orbit(u, v) {
  const r = 74 + 22 * cos(v);
  return [r * cos(u), r * sin(u), 23 * sin(v) + 32 * cos(2 * u)];
}

export function draw(canvas, name) {
  const ctx = canvas.getContext('2d');
  const [surface, tilt, twist, rows, columns] = {
    original: [orbit, .85, .4, 72, 310],
    base: [sphere, .29, -.4, 74, 220],
    sft: [ribbon, .82, -.57, 54, 370],
    rl: [knot, .23, -.27, 42, 450],
  }[name];
  canvas.width = canvas.height = 900;
  ctx.scale(3, 3);
  ctx.translate(150, 150);
  ctx.rotate(twist);
  ctx.globalCompositeOperation = 'lighter';
  const color = getComputedStyle(canvas).getPropertyValue('--accent').trim();
  ctx.fillStyle = color;
  let seed = 100;
  const random = () => (seed = (1664525 * seed + 1013904223) >>> 0) / 2 ** 32;
  for (let i = 0; i < 1100; i++) {
    const u = random() * tau, r = random() * 130;
    ctx.globalAlpha = random() * .65 * (1 - (r / 130) ** 3);
    ctx.fillRect(cos(u) * r, sin(u) * r, .85, .85);
  }
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < columns; i++) {
      const u = tau * (i + (j % 2) / 2) / columns;
      const v = tau * (j + .5) / rows;
      const [x, y, z] = surface(u, v);
      const depth = (y * sin(tilt) + z * cos(tilt)) / 100;
      const screenY = y * cos(tilt) - z * sin(tilt);
      const size = .95 + .35 * depth;
      ctx.globalAlpha = Math.min(1, .52 + .46 * depth + .12 * sin(v * 4 + u * 2));
      ctx.fillRect(x, screenY, size, size);
    }
  }
}
