import Navbar from "./components/Navbar";
import Hero from "./components/Hero";
import Marquee from "./components/Marquee";
import About from "./components/About";
import Interests from "./components/Interests";
import Projects from "./components/Projects";
import Footer from "./components/Footer";
import PitStop from "./components/PitStop";
import StartLights from "./components/StartLights";
import EggToss from "./components/EggToss";
import NightSky from "./components/NightSky";
import { ChaosProvider, useChaos } from "./chaos/ChaosContext";
import { LanguageProvider } from "./i18n/LanguageContext";
import "./App.css";

// Chaos level 1: after the start lights, a chibi car pits in the middle of the screen every 30s.
// Level 2 swaps the pit stop for pixel eggs thrown at the screen. Only one level's effect runs at a time.
function ChaosLayer() {
  const { level, lights } = useChaos();
  return (
    <>
      {level === 1 && lights !== "on" && <PitStop />}
      {level === 2 && <EggToss />}
      <StartLights />
    </>
  );
}

export default function App() {
  return (
    <LanguageProvider>
      <ChaosProvider>
        <div className="app">
          <NightSky />
          <div className="scanlines" aria-hidden="true" />
          <div className="grain" aria-hidden="true" />
          <ChaosLayer />

          <Navbar />
          <main>
            <Hero />
            <Marquee />
            <About />
            <Interests />
            <Projects />
          </main>
          <Footer />
        </div>
      </ChaosProvider>
    </LanguageProvider>
  );
}
