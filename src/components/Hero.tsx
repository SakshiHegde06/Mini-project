import { useEffect, useRef, useState } from 'react';
import { HERO_LINES } from '../data/screeningData';
import { usePrefersReducedMotion } from '../hooks/usePrefersReducedMotion';

export function Hero() {
  const reducedMotion = usePrefersReducedMotion();
  const [typedText, setTypedText] = useState<string>(HERO_LINES[0]);
  const [eyeOffset, setEyeOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const eyeRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    if (reducedMotion) {
      setTypedText(HERO_LINES[0]);
      return;
    }

    let lineIndex = 0;
    let charIndex = 0;
    let deleting = false;
    let timerId: number;

    setTypedText('');

    const tick = () => {
      const currentLine = HERO_LINES[lineIndex];
      charIndex += deleting ? -1 : 1;
      setTypedText(currentLine.slice(0, charIndex));

      let delay = deleting ? 22 : 48;
      if (!deleting && charIndex === currentLine.length) {
        deleting = true;
        delay = 1600;
      } else if (deleting && charIndex === 0) {
        deleting = false;
        lineIndex = (lineIndex + 1) % HERO_LINES.length;
        delay = 350;
      }

      timerId = window.setTimeout(tick, delay);
    };

    timerId = window.setTimeout(tick, 48);
    return () => window.clearTimeout(timerId);
  }, [reducedMotion]);

  useEffect(() => {
    const handleMouseMove = (event: MouseEvent) => {
      const eye = eyeRef.current;
      if (!eye) return;
      const rect = eye.getBoundingClientRect();
      const dx = (event.clientX - (rect.left + rect.width / 2)) / window.innerWidth;
      const dy = (event.clientY - (rect.top + rect.height / 2)) / window.innerHeight;
      setEyeOffset({
        x: Math.max(-1, Math.min(1, dx * 2.4)) * 26,
        y: Math.max(-1, Math.min(1, dy * 2.4)) * 14,
      });
    };

    window.addEventListener('mousemove', handleMouseMove);
    return () => window.removeEventListener('mousemove', handleMouseMove);
  }, []);

  return (
    <header className="hero">
      <div className="wrap">
        <div>
          <h1 className="tw" aria-label={HERO_LINES[0]}>
            <span>{typedText}</span>
            <span className="caret" aria-hidden="true" />
          </h1>
          <p className="lead">
            RetinaScreen reads ultra-widefield (UWF) fundus images and flags diabetic retinopathy
            and macular edema, with fewer false alarms from colour and lighting differences.
          </p>
          <a className="cta" href="#try">
            Screen an image
          </a>
        </div>

        <svg
          ref={eyeRef}
          className="eye"
          id="eye"
          viewBox="0 0 400 240"
          role="img"
          aria-label="Animated eye that follows the cursor"
        >
          <defs>
            <radialGradient id="ir" cx="50%" cy="50%" r="50%">
              <stop offset="0" stopColor="#2E8C99" />
              <stop offset=".65" stopColor="#14606B" />
              <stop offset=".92" stopColor="#0A3A42" />
              <stop offset="1" stopColor="#F2B857" />
            </radialGradient>
            <radialGradient id="sc" cx="50%" cy="50%" r="60%">
              <stop offset=".6" stopColor="#E8F1F2" />
              <stop offset="1" stopColor="#B8CDD2" />
            </radialGradient>
            <clipPath id="cl">
              <path d="M10 120Q200 -34 390 120Q200 274 10 120Z" />
            </clipPath>
          </defs>
          <g className="lids">
            <path d="M10 120Q200 -34 390 120Q200 274 10 120Z" fill="url(#sc)" />
            <g clipPath="url(#cl)">
              <path
                d="M30 118q40-6 80-4M300 122q40 2 70-4M50 140q40 8 70 6"
                stroke="#D9858A"
                strokeWidth="1.2"
                fill="none"
                opacity=".6"
              />
              <g
                className="eye-ball"
                style={{ transform: `translate(${eyeOffset.x}px, ${eyeOffset.y}px)` }}
              >
                <circle cx="200" cy="120" r="80" fill="url(#ir)" />
                <circle
                  cx="200"
                  cy="120"
                  r="58"
                  fill="none"
                  stroke="rgba(255,255,255,.16)"
                  strokeWidth="38"
                  strokeDasharray="2 7"
                />
                <g>
                  <circle cx="200" cy="120" r="30" fill="#02080A" />
                  <circle cx="188" cy="107" r="8" fill="#fff" opacity=".9" />
                  <circle cx="214" cy="134" r="3.5" fill="#fff" opacity=".6" />
                </g>
              </g>
            </g>
            <path
              d="M10 120Q200 -34 390 120Q200 274 10 120Z"
              fill="none"
              stroke="#5CC3CF"
              strokeWidth="2.5"
            />
          </g>
        </svg>
      </div>
    </header>
  );
}

