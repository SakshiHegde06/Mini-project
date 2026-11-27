import { HOW_IT_WORKS_STEPS } from '../data/screeningData';
import { useRevealOnScroll } from '../hooks/useRevealOnScroll';

export function HowItWorksSection() {
  const { ref, visible } = useRevealOnScroll<HTMLDivElement>();

  return (
    <section className="how" id="how">
      <div className="wrap">
        <div ref={ref} className={`rv ${visible ? 'in' : ''}`}>
          <h2 className="sec-h">How RetinaScreen reduces false alarms</h2>
          <p className="sec-p">
            Every image is cleaned first, then three models each answer one question. Their answers
            combine into a single screening decision.
          </p>
          <div className="flow">
            {HOW_IT_WORKS_STEPS.map((step, index) => (
              <div key={step.title}>
                <i>{index + 1}</i>
                <h3>{step.title}</h3>
                <p>{step.description}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

