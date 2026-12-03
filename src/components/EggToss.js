import { useEffect, useRef, useState } from "react";

// Chaos level 2: pixel-art eggs get thrown at the screen. Each one flies in
// from off-screen (white, brown, speckled blue, or a rare golden one), spinning, hits a random spot, splats, drips a little, and fades.
// Purely decorative: pointer-events are off so the page stays usable.

// One character per pixel. "." = empty. Each egg type below recolours these.
const BASE = {
  X: "#3a2a1c", // outline
  W: "#f3e6cc", // shell
  H: "#fffaf0", // highlight
  S: "#d6c09a", // shell shade
  D: "#5b4a3a", // speckles
  G: "#fdfdf6", // egg white
  g: "#e9e6d6", // egg white edge
  Y: "#ffc21a", // yolk
  O: "#ff9a00", // yolk shade
  L: "#fff3a8", // yolk shine
  K: "#ffffff", // sparkle
};

const EGG = [
  "....XXXX....",
  "...XWWWWX...",
  "..XWWWWWWX..",
  "..XWHWWWWX..",
  ".XWHHWWWWWX.",
  ".XWHWWWWWWX.",
  "XWWHWWWWWWWX",
  "XWWWWWWWWWWX",
  "XWWWWWWWWWSX",
  "XWWWWWWWWWSX",
  "XWWWWWWWWSSX",
  ".XWWWWWWWSX.",
  ".XSWWWWWSSX.",
  "..XXSSSSXX..",
  "....XXXX....",
];

const SPECKLED_EGG = [
  "....XXXX....",
  "...XWWDWX...",
  "..XWWWWWWX..",
  "..XWHWWDWX..",
  ".XWHHWWWWWX.",
  ".XWHWWDWWWX.",
  "XWDHWWWWWDWX",
  "XWWWWWWWWWWX",
  "XWWWDWWWWWSX",
  "XWWWWWWDWWSX",
  "XWDWWWWWWSSX",
  ".XWWWWDWWSX.",
  ".XSWWWWWSSX.",
  "..XXSDSSXX..",
  "....XXXX....",
];

const SPLAT = [
  "....G.....G.......",
  ".G...GG..GGG...G..",
  ".....GGGGGGGG.....",
  "..GGGGGGGGGGGGG...",
  ".GGGGGGGYYYGGGGG.G",
  "G.GGGGGYLYYYGGGG..",
  "..GGGGYLYYYYOGGGG.",
  ".GGGGGYYYYYYOGGGGG",
  "..GGGGYYYYYOOGGGg.",
  ".GGGGGGYOOOOGGGGG.",
  "..gGGGGGGGGGGGGg..",
  "...GGGGGGGGGGGG.G.",
  "..G.gGGG.GGGGg....",
  ".....G...GGG......",
  ".........GG.......",
  ".........G........",
];

// The golden egg's splat glitters
const GOLD_SPLAT = [
  "..K.G.....G....K..",
  ".G...GG..GGG...G..",
  "K....GGGGGGGG.....",
  "..GGGGGGGKGGGGG..K",
  ".GGGGGGGYYYGGGGG.G",
  "G.GKGGGYLYYYGGGG..",
  "..GGGGYLYYYYOGGKG.",
  ".GGGGGYYYYYYOGGGGG",
  "..GGGGYYYYYOOGGGg.",
  ".GGGKGGYOOOOGGGGG.",
  "..gGGGGGGGGGGKGg..",
  "...GGGGGGGGGGGG.G.",
  "K.G.gGGG.GGGGg..K.",
  ".....G...GGG......",
  ".........GG.......",
  "....K....G........",
];

// weight = how often each type gets thrown (golden is the rare one)
const TYPES = [
  { name: "white", weight: 4, egg: EGG, splat: SPLAT, colors: {} },
  {
    name: "brown",
    weight: 3,
    egg: EGG,
    splat: SPLAT,
    colors: { W: "#c98b55", H: "#e8b483", S: "#9a5f32", X: "#3a2212" },
  },
  {
    name: "speckled",
    weight: 3,
    egg: SPECKLED_EGG,
    splat: SPLAT,
    colors: { W: "#a9dcd6", H: "#dcf5f2", S: "#74b0aa", D: "#3e6b60", X: "#1f3a36" },
  },
  {
    name: "golden",
    weight: 1,
    egg: EGG,
    splat: GOLD_SPLAT,
    colors: {
      W: "#ffcf33",
      H: "#fff4a8",
      S: "#d58f00",
      X: "#5e3b00",
      G: "#ffe37a",
      g: "#e7b42c",
      Y: "#fff6c4",
      L: "#ffffff",
      O: "#f0a500",
    },
  },
];
const TOTAL_WEIGHT = TYPES.reduce((n, t) => n + t.weight, 0);

function pickType() {
  let r = Math.random() * TOTAL_WEIGHT;
  for (const t of TYPES) {
    r -= t.weight;
    if (r < 0) return t;
  }
  return TYPES[0];
}

function Pixels({ grid, colors, className }) {
  const palette = { ...BASE, ...colors };
  const w = grid[0].length;
  const h = grid.length;
  const rects = [];
  grid.forEach((row, y) =>
    [...row].forEach((c, x) => {
      if (c !== ".") rects.push(<rect key={`${x}-${y}`} x={x} y={y} width="1.02" height="1.02" fill={palette[c]} />);
    })
  );
  return (
    <svg className={className} viewBox={`0 0 ${w} ${h}`} shapeRendering="crispEdges" aria-hidden="true">
      {rects}
    </svg>
  );
}

const FLY_MS = 550;
const STAY_MS = 3200;
const MAX_ON_SCREEN = 10;
const rand = (a, b) => a + Math.random() * (b - a);

function makeEgg(id) {
  const W = window.innerWidth;
  const H = window.innerHeight;
  // Medium: roughly 55-85px wide on desktop, a bit smaller on phones
  const k = Math.min(1, Math.max(0.65, W / 1100));
  const size = rand(55, 85) * k;
  const x = rand(0.08, 0.92) * W;
  const y = rand(0.12, 0.85) * H;
  // Thrown from just off a random edge (mostly from below, like it came from the crowd)
  const side = Math.random();
  let fromX, fromY;
  if (side < 0.5) [fromX, fromY] = [rand(-0.2, 1.2) * W, H + 120];
  else if (side < 0.75) [fromX, fromY] = [-120, rand(0.3, 1) * H];
  else [fromX, fromY] = [W + 120, rand(0.3, 1) * H];
  return {
    id,
    type: pickType(),
    x,
    y,
    size,
    dx: fromX - x,
    dy: fromY - y,
    spin: (Math.random() < 0.5 ? -1 : 1) * rand(360, 900),
    tilt: rand(-40, 40),
    hit: false,
  };
}

export default function EggToss() {
  const [eggs, setEggs] = useState([]);
  const nextId = useRef(0);

  useEffect(() => {
    let timer;
    const timers = new Set();
    const later = (fn, ms) => {
      const t = setTimeout(() => {
        timers.delete(t);
        fn();
      }, ms);
      timers.add(t);
    };

    const throwOne = () => {
      const egg = makeEgg(nextId.current++);
      setEggs((list) => [...list.slice(-(MAX_ON_SCREEN - 1)), egg]);
      later(() => setEggs((list) => list.map((e) => (e.id === egg.id ? { ...e, hit: true } : e))), FLY_MS);
      later(() => setEggs((list) => list.filter((e) => e.id !== egg.id)), FLY_MS + STAY_MS);
      timer = setTimeout(throwOne, rand(600, 1700));
    };
    timer = setTimeout(throwOne, 300);

    return () => {
      clearTimeout(timer);
      timers.forEach(clearTimeout);
    };
  }, []);

  return (
    <div className="eggs" aria-hidden="true">
      {eggs.map((e) => (
        <div
          key={e.id}
          className="eggs__egg"
          style={{
            left: e.x,
            top: e.y,
            width: e.hit ? e.size * 1.7 : e.size,
            "--dx": `${e.dx}px`,
            "--dy": `${e.dy}px`,
            "--spin": `${e.spin}deg`,
            "--tilt": `${e.tilt}deg`,
            "--fly": `${FLY_MS}ms`,
            "--stay": `${STAY_MS}ms`,
          }}
        >
          {e.hit ? (
            <Pixels grid={e.type.splat} colors={e.type.colors} className="eggs__splat" />
          ) : (
            <Pixels grid={e.type.egg} colors={e.type.colors} className="eggs__flying" />
          )}
        </div>
      ))}
    </div>
  );
}
