import { ABOUT_ITEMS } from '../data/screeningData';
import { useRevealOnScroll } from '../hooks/useRevealOnScroll';

export function AboutSection() {
  const { ref, visible } = useRevealOnScroll<HTMLDivElement>();

  return (
    <section id="about">
      <div className="wrap">
        <div ref={ref} className={`rv ${visible ? 'in' : ''}`}>
          <h2 className="sec-h">Diabetes can damage the tiny blood vessels at the back of the eye</h2>
          <p className="sec-p">
            The retina is the light-sensing layer behind the eye. High blood sugar over many years
            weakens its vessels, often with no symptoms until vision is already affected.
          </p>
          <div className="about">
            <div>
              {ABOUT_ITEMS.map((item) => (
                <div className="def" key={item.title}>
                  <h3>{item.title}</h3>
                  <p>{item.description}</p>
                </div>
              ))}
            </div>

            <svg
              className="fundus"
              viewBox="0 0 400 400"
              role="img"
              aria-label="Diagram of a retina showing the optic disc and macula"
            >
              <defs>
                <radialGradient id="fg" cx="50%" cy="50%" r="50%">
                  <stop offset="0" stopColor="#E9953F" />
                  <stop offset=".7" stopColor="#C9622A" />
                  <stop offset="1" stopColor="#6E2812" />
                </radialGradient>
                <radialGradient id="od">
                  <stop offset="0" stopColor="#FFF0B8" />
                  <stop offset="1" stopColor="#F0BE5A" stopOpacity="0" />
                </radialGradient>
              </defs>
              <circle cx="200" cy="200" r="190" fill="url(#fg)" />
              <g
                fill="none"
                stroke="#6E120E"
                strokeWidth="4"
                strokeLinecap="round"
                opacity=".7"
              >
                <path d="M290 190Q330 120 380 90" />
                <path d="M290 190Q340 190 392 200" />
                <path d="M290 190Q330 260 372 300" />
                <path d="M290 190Q250 120 230 60" />
                <path d="M290 190Q250 260 240 340" />
              </g>
              <circle cx="290" cy="190" r="34" fill="url(#od)" />
              <circle
                cx="150"
                cy="205"
                r="44"
                fill="none"
                stroke="#fff"
                strokeWidth="2"
                strokeDasharray="5 5"
              />
              <circle cx="150" cy="205" r="22" fill="#5A190A" opacity=".55" />
              <g fill="#FFEB96" opacity=".9">
                <circle cx="120" cy="190" r="4" />
                <circle cx="140" cy="235" r="5" />
                <circle cx="175" cy="240" r="3" />
                <circle cx="165" cy="175" r="3" />
              </g>
              <text x="95" y="275">
                Macula (DME)
              </text>
              <text x="262" y="245">
                Optic disc
              </text>
            </svg>
          </div>
        </div>
      </div>
    </section>
  );
}

