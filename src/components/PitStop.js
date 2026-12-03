import { useEffect, useMemo, useRef, useState } from "react";
import { DRIVERS, TEAMS } from "./chibi/drivers";
import { sideCarSVG } from "./chibi/art";

// Chaos level 1: every 30 seconds a team radio message pops up ("BOX BOX..."),
// then that driver's chibi car pulls into a pit box in the middle of the screen,
// seen side-on. A crew in the team's colours jacks it up, swaps both visible tyres
// while the timer runs, and the car launches away.
// The stop itself is one CSS timeline of PIT_MS (keyframes in App.css, "pit stop");
// this component picks the car and message, runs the timer and spaces the stops out.

const EVERY_MS = 30000;
const FIRST_MS = 2200;      // after lights out, once the "away we go" message clears
const RADIO_MS = 4000;      // radio card on screen before the car arrives
const PIT_MS = 6000;        // must match --pit-total in App.css
const STOPPED_AT = 1200;    // car has stopped in the box (ms into the pit timeline)
const RELEASED_AT = 3450;   // jacks down, car goes
const INK = "#0b0a08";

const MESSAGES = [
  "BOX BOX, BOX BOX. SOFTS ARE READY.",
  "PLAN B. WE ARE GOING PLAN B.",
  "STAY OUT, STAY OUT... NO WAIT. BOX BOX!",
  "TYRES ARE GONE. BOX THIS LAP.",
  "THE CREW IS READY. LET'S MAKE IT A QUICK ONE.",
  "GAP BEHIND IS 23 SECONDS. BOX NOW.",
  "BOX, BOX. MIND THE PIT ENTRY LINE.",
  "WE'RE GOING TO HARDS. BOX BOX.",
  "IS IT RAINING? ...OK. BOX FOR INTERS.",
  "PUSH NOW, PUSH. AND BOX AT THE END OF THIS LAP.",
];

// Chunky 5x7 pixel digits for the car number
const DIGITS = {
  0: ["01110", "11011", "11011", "11011", "11011", "11011", "01110"],
  1: ["00110", "01110", "11110", "00110", "00110", "00110", "11111"],
  2: ["01110", "11011", "00011", "00110", "01100", "11000", "11111"],
  3: ["11110", "00011", "00011", "01110", "00011", "00011", "11110"],
  4: ["00011", "00111", "01011", "11011", "11111", "00011", "00011"],
  5: ["11111", "11000", "11110", "00011", "00011", "11011", "01110"],
  6: ["00110", "01100", "11000", "11110", "11011", "11011", "01110"],
  7: ["11111", "00011", "00110", "00110", "01100", "01100", "01100"],
  8: ["01110", "11011", "11011", "01110", "11011", "11011", "01110"],
  9: ["01110", "11011", "11011", "01111", "00011", "00110", "01100"],
};

function PixelNumber({ n }) {
  const chars = String(n).split("");
  const w = chars.length * 6 - 1;
  const rects = [];
  chars.forEach((c, i) =>
    DIGITS[c].forEach((row, y) =>
      [...row].forEach((v, x) => v === "1" && rects.push(<rect key={`${i}-${x}-${y}`} x={i * 6 + x} y={y} width="1.02" height="1.02" />))
    )
  );
  return (
    <svg className="radio__num" viewBox={`0 0 ${w} 7`} shapeRendering="crispEdges" aria-hidden="true">
      {rects}
    </svg>
  );
}

// Team colour that stays readable on the dark card: the first of suit / panel / pipe
// that is bright enough (by its strongest channel, so Ferrari red counts but navy doesn't)
function accent(team) {
  const bright = (hex) => {
    const v = parseInt(hex.slice(1), 16);
    return Math.max(v >> 16, (v >> 8) & 255, v & 255) >= 150;
  };
  return [team.suit, team.panel, team.pipe].find(bright) || team.pipe;
}

// Side-on wheel, spokes so you can see it spin. compound = sidewall stripe colour.
const tyreSVG = (compound) => `<svg viewBox="-50 -50 100 100" aria-hidden="true">
  <circle r="48" fill="#26221e" stroke="${INK}" stroke-width="3"/>
  <circle r="39" fill="none" stroke="${compound}" stroke-width="4"/>
  <circle r="29" fill="#3a3632" stroke="${INK}" stroke-width="2"/>
  ${[0, 72, 144, 216, 288].map((a) => `<path d="M0 0 V-26" transform="rotate(${a})" stroke="#9aa0a8" stroke-width="6" stroke-linecap="round"/>`).join("")}
  <circle r="8" fill="#c9ced6" stroke="${INK}" stroke-width="2"/>
</svg>`;

// Standing chibi crew member facing right (flip = facing left). Feet at the bottom of the box.
function crewSVG(team, tool, flip) {
  const o = `stroke="${INK}" stroke-width="2.2" stroke-linejoin="round"`;
  const held =
    tool === "gun"
      ? `<rect x="6" y="-29" width="12" height="5" rx="2.5" fill="${team.suit}" ${o}/>
         <rect x="14" y="-31" width="12" height="9" rx="2" fill="#3b3b3b" ${o}/>
         <rect x="25" y="-28" width="5" height="3" fill="#9aa0a8"/>`
      : `<path d="M8 -26 L44 -16" stroke="#c9ced6" stroke-width="5" stroke-linecap="round"/>
         <path d="M8 -26 L44 -16" stroke="${INK}" stroke-width="1.2" stroke-linecap="round" opacity=".5"/>
         <rect x="40" y="-24" width="8" height="12" rx="2" fill="${team.pipe}" ${o}/>
         <circle cx="12" cy="-6" r="3" fill="#3b3b3b"/>
         <rect x="4" y="-27" width="10" height="5" rx="2.5" fill="${team.suit}" ${o}/>`;
  return `<svg viewBox="-22 -50 74 52" aria-hidden="true"><g ${flip ? 'transform="translate(30 0) scale(-1 1)"' : ""}>
    <rect x="-8" y="-17" width="6" height="16" rx="2" fill="${team.panel}" ${o}/>
    <rect x="2" y="-17" width="6" height="16" rx="2" fill="${team.panel}" ${o}/>
    <rect x="-10" y="-3" width="9" height="4" rx="1.5" fill="${INK}"/><rect x="1" y="-3" width="9" height="4" rx="1.5" fill="${INK}"/>
    <rect x="-11" y="-33" width="22" height="20" rx="6" fill="${team.suit}" ${o}/>
    <path d="M-10 -22 H10" stroke="${team.pipe}" stroke-width="2.6"/>
    ${held}
    <circle cx="0" cy="-38" r="11" fill="${team.panel}" ${o}/>
    <rect x="1" y="-41" width="10" height="5.5" rx="2.7" fill="#1b1b1b"/>
    <path d="M-9 -44 Q0 -51 9 -44" stroke="${team.pipe}" stroke-width="2.4" fill="none"/>
  </g></svg>`;
}

// Positions in em inside the 24em x 10.6em car box (the side car's viewBox / 10; ground at the bottom)
const WHEELS = [
  { key: "rear", left: 3.2, top: 5.6, size: 4.8, out: -1 },
  { key: "front", left: 17.5, top: 6.2, size: 4.2, out: 1 },
];
// x = where the crew member's body is (tools reach 3em for a gun, 4.8em for a jack); wait = how far back they stand before the car arrives
const CREW = [
  { key: "rear-jack", x: -2.8, tool: "jack", flip: false, wait: -1.6 },
  { key: "rear-gun", x: 8.7, tool: "gun", flip: true, wait: 1.4 },
  { key: "front-gun", x: 16.6, tool: "gun", flip: false, wait: -1.4 },
  { key: "front-jack", x: 27.8, tool: "jack", flip: true, wait: 1.6 },
];

function Timer({ final }) {
  const el = useRef(null);
  useEffect(() => {
    const start = performance.now();
    let raf;
    const tick = (now) => {
      const k = Math.min(1, Math.max(0, (now - start - STOPPED_AT) / (RELEASED_AT - STOPPED_AT)));
      if (el.current) el.current.textContent = `${(final * k).toFixed(2)}s`;
      if (k < 1) raf = requestAnimationFrame(tick);
      else el.current?.parentElement.classList.add("is-done");
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [final]);
  return <b ref={el}>0.00s</b>;
}

function Radio({ driver, message, color }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    let i = 0;
    let t;
    const type = () => {
      i += 1;
      setShown(i);
      if (i < message.length) t = setTimeout(type, 32);
    };
    t = setTimeout(type, 450);
    return () => clearTimeout(t);
  }, [message]);
  const surname = driver.name.split(" ").slice(-1)[0].toUpperCase();
  return (
    <div className="radio" style={{ "--accent": color, "--team": TEAMS[driver.team].suit }}>
      <p className="radio__title">
        <span>{surname}</span>
        <span>RADIO</span>
      </p>
      <div className="radio__band">
        <PixelNumber n={driver.num} />
        <span className="radio__wave">
          {Array.from({ length: 7 }, (_, i) => (
            <i key={i} style={{ animationDelay: `${(i * 97) % 400}ms` }} />
          ))}
        </span>
      </div>
      <p className="radio__quote">
        “{message.slice(0, shown)}
        {shown >= message.length ? "”" : <span className="radio__caret">▌</span>}
      </p>
    </div>
  );
}

function Pit({ driver, final }) {
  const team = TEAMS[driver.team];
  const car = useMemo(() => sideCarSVG(driver, "-pit"), [driver]);
  const oldTyre = useMemo(() => tyreSVG("#ffd400"), []);
  const newTyre = useMemo(() => tyreSVG("#ff2b2b"), []);
  return (
    <div className="pit__stage" style={{ "--team": team.suit, "--team-2": team.panel, "--team-3": team.pipe }}>
      <div className="pit__lane" />
      <div className="pit__timer">
        <i className="pit__lamp" />
        <span>PIT STOP</span>
        <Timer final={final} />
        <small>
          {team.name} · #{driver.num}
        </small>
      </div>

      <div className="pit__car">
        <div className="pit__lift">
          <span className="pit__body" dangerouslySetInnerHTML={{ __html: car }} />
          {WHEELS.map((w) => (
            <div
              key={w.key}
              className="pit__wheel"
              style={{ left: `${w.left}em`, top: `${w.top}em`, width: `${w.size}em`, height: `${w.size}em`, "--out": w.out }}
            >
              <i className="pit__hub" />
              <i className="pit__tyre pit__tyre--old" dangerouslySetInnerHTML={{ __html: oldTyre }} />
              <i className="pit__tyre pit__tyre--new" dangerouslySetInnerHTML={{ __html: newTyre }} />
              <i className="pit__spark" />
            </div>
          ))}
        </div>
      </div>

      {CREW.map((c) => (
        <div
          key={c.key}
          className="pit__crew"
          style={{ left: `${c.x - (c.flip ? 5.2 : 2.2)}em`, "--wait": `${c.wait}em` }}
          dangerouslySetInnerHTML={{ __html: crewSVG(team, c.tool, c.flip) }}
        />
      ))}
    </div>
  );
}

function pickDriver(lastTeam) {
  const pool = DRIVERS.filter((d) => d.team !== lastTeam);
  return pool[Math.floor(Math.random() * pool.length)];
}

export default function PitStop() {
  const [stop, setStop] = useState(null);
  const n = useRef(0);
  const lastTeam = useRef(null);

  useEffect(() => {
    const timers = [];
    const go = () => {
      const driver = pickDriver(lastTeam.current);
      lastTeam.current = driver.team;
      const id = n.current++;
      setStop({
        id,
        phase: "radio",
        driver,
        message: MESSAGES[Math.floor(Math.random() * MESSAGES.length)],
        final: 1.85 + Math.random() * 0.9,
      });
      timers.push(setTimeout(() => setStop((s) => (s?.id === id ? { ...s, phase: "pit" } : s)), RADIO_MS));
      timers.push(setTimeout(() => setStop((s) => (s?.id === id ? null : s)), RADIO_MS + PIT_MS));
    };
    timers.push(setTimeout(go, FIRST_MS));
    const every = setInterval(go, EVERY_MS);
    return () => {
      timers.forEach(clearTimeout);
      clearInterval(every);
    };
  }, []);

  return (
    <div className="pit" aria-hidden="true">
      {stop?.phase === "radio" && (
        <Radio key={stop.id} driver={stop.driver} message={stop.message} color={accent(TEAMS[stop.driver.team])} />
      )}
      {stop?.phase === "pit" && <Pit key={stop.id} driver={stop.driver} final={stop.final} />}
    </div>
  );
}
