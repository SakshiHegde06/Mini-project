import { useCallback, useEffect, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent, KeyboardEvent } from 'react';
import {
  ANALYSIS_STEPS,
  DEMO_RESULTS,
  OUTCOME_COPY,
  OUTCOME_OPTIONS,
} from '../data/screeningData';
import { useRevealOnScroll } from '../hooks/useRevealOnScroll';
import { analyzeRetinalImage, fetchPredictionHistory } from '../services/predictionApi';
import type {
  BackendAnalysisType,
  BackendPrediction,
  MetricTuple,
  OutcomeKind,
  ScreeningMode,
} from '../types/screening';
import {
  CANVAS_SIZE,
  drawGradCamDataUrl,
  drawImageCover,
  drawSampleFundus,
  drawSimulatedDemoHeatmap,
} from '../utils/fundusCanvas';

interface MetricCardProps {
  title: string;
  metric: MetricTuple | null;
  animateBars: boolean;
}

function MetricCard({ title, metric, animateBars }: MetricCardProps) {
  if (!metric) {
    return (
      <div className="card">
        <div className="k">{title}</div>
        <div className="v">Not run</div>
        <div className="c">Image quality is too low.</div>
      </div>
    );
  }

  const [label, confidence] = metric;
  const percent = Math.round(confidence * 100);

  return (
    <div className="card">
      <div className="k">{title}</div>
      <div className="v">{label}</div>
      <div className="bar">
        <i style={{ width: animateBars ? `${percent}%` : '0%' }} />
      </div>
      <div className="c">Confidence {percent}%</div>
    </div>
  );
}

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function formatClassDisplay(
  analysisType: BackendAnalysisType,
  predictedClass: number,
  predictedLabel: string,
): { title: string; classMeta: string } {
  const isNumericOnly = predictedLabel.trim() === String(predictedClass);
  const title = isNumericOnly
    ? `${analysisType} Class ${predictedClass}`
    : predictedLabel;
  return {
    title,
    classMeta: `Numeric class: ${predictedClass}`,
  };
}

const DR_SEVERITY_STAGES: Record<string, { label: string; severity: string }> = {
  '0': { label: 'No apparent DR', severity: 'None (Normal)' },
  '1': { label: 'Mild NPDR', severity: 'Mild (Non-referable)' },
  '2': { label: 'Moderate NPDR', severity: 'Moderate (Referable)' },
  '3': { label: 'Severe NPDR', severity: 'Severe (Referable)' },
  '4': { label: 'PDR', severity: 'Proliferative / Critical (Referable)' },
};

function formatProbabilityClassName(
  analysisType: BackendAnalysisType,
  classKey: string,
): string {
  if (analysisType === 'DME') {
    if (classKey === '0') return 'Normal';
    if (classKey === '1') return 'DME';
  }
  if (analysisType === 'DR_UWF' || analysisType === 'DR') {
    if (classKey in DR_SEVERITY_STAGES) return DR_SEVERITY_STAGES[classKey].label;
  }
  if (analysisType === 'DETAILED_PIPELINE') {
    const pipelineLabels: Record<string, string> = {
      '0': 'Normal (Good quality)',
      '1': 'Refer to specialist',
      '2': 'Retake image (Bad quality)',
    };
    if (classKey in pipelineLabels) return pipelineLabels[classKey];
  }
  return `Class ${classKey}`;
}

function canvasToPngFile(canvas: HTMLCanvasElement, filename: string): Promise<File> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error('Could not export sample image for upload.'));
        return;
      }
      resolve(new File([blob], filename, { type: 'image/png' }));
    }, 'image/png');
  });
}

export function ScreeningSection() {
  const { ref: revealRef, visible } = useRevealOnScroll<HTMLDivElement>();

  const stageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const originalCamCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayBaseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const heatmapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const resultsRef = useRef<HTMLDivElement | null>(null);
  const sectionRef = useRef<HTMLElement | null>(null);
  const scanTimerRef = useRef<number | null>(null);

  const [imageLoaded, setImageLoaded] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [sourceDims, setSourceDims] = useState<{ width: number; height: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [activeStep, setActiveStep] = useState<number>(-1);

  const [mode, setMode] = useState<ScreeningMode>('live');
  const [analysisType, setAnalysisType] = useState<BackendAnalysisType>('DETAILED_PIPELINE');
  const [selectedOutcome, setSelectedOutcome] = useState<OutcomeKind>('refer');

  const [displayedOutcome, setDisplayedOutcome] = useState<OutcomeKind | null>(null);
  const [liveResult, setLiveResult] = useState<BackendPrediction | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const [history, setHistory] = useState<BackendPrediction[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const [animateBars, setAnimateBars] = useState(false);
  const [heatmapOpacity, setHeatmapOpacity] = useState(70);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const page = await fetchPredictionHistory(0, 6);
      setHistory(page.items);
    } catch (err) {
      setHistoryError(
        err instanceof Error ? err.message : 'Unable to fetch recent predictions.',
      );
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    return () => {
      if (scanTimerRef.current !== null) {
        window.clearInterval(scanTimerRef.current);
      }
    };
  }, []);

  const hasResult = displayedOutcome !== null || liveResult !== null;

  useEffect(() => {
    if (!hasResult) {
      setAnimateBars(false);
      return;
    }

    const showCam =
      (displayedOutcome !== null && displayedOutcome !== 'retake') || liveResult !== null;

    if (showCam) {
      const sourceCanvas = stageCanvasRef.current;
      const origCtx = originalCamCanvasRef.current?.getContext('2d');
      const baseCtx = overlayBaseCanvasRef.current?.getContext('2d');
      const heatCtx = heatmapCanvasRef.current?.getContext('2d');

      if (sourceCanvas && origCtx && baseCtx && heatCtx) {
        origCtx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        origCtx.drawImage(sourceCanvas, 0, 0);
        baseCtx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        baseCtx.drawImage(sourceCanvas, 0, 0);

        if (liveResult !== null) {
          if (liveResult.gradcamImage) {
            void drawGradCamDataUrl(heatCtx, liveResult.gradcamImage, sourceDims);
          } else {
            heatCtx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
          }
        } else if (displayedOutcome !== null) {
          drawSimulatedDemoHeatmap(heatCtx, displayedOutcome === 'refer');
        }
      }
    }

    const frameId = window.requestAnimationFrame(() => {
      setAnimateBars(true);
    });
    resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });

    return () => window.cancelAnimationFrame(frameId);
  }, [displayedOutcome, liveResult, hasResult, sourceDims]);

  const markImageReady = (
    file: File | null,
    dims: { width: number; height: number } | null = null,
  ) => {
    setImageLoaded(true);
    setSelectedFile(file);
    setSourceDims(dims);
    setDisplayedOutcome(null);
    setLiveResult(null);
    setApiError(null);
    setActiveStep(-1);
  };

  const loadFile = (file: File | undefined | null) => {
    if (!file || !file.type.startsWith('image/')) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const ctx = stageCanvasRef.current?.getContext('2d');
        if (!ctx) return;
        drawImageCover(ctx, img);
        markImageReady(file, { width: img.naturalWidth, height: img.naturalHeight });
      };
      if (typeof reader.result === 'string') {
        img.src = reader.result;
      }
    };
    reader.readAsDataURL(file);
  };

  const handleUseSample = async () => {
    if (scanning) return;
    const canvas = stageCanvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    drawSampleFundus(ctx);
    const sampleDims = { width: CANVAS_SIZE, height: CANVAS_SIZE };
    try {
      const sampleFile = await canvasToPngFile(canvas, 'sample-fundus.png');
      markImageReady(sampleFile, sampleDims);
    } catch {
      markImageReady(null, sampleDims);
    }
  };

  const openFilePicker = () => {
    if (scanning) return;
    fileInputRef.current?.click();
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    loadFile(event.target.files?.[0]);
    event.target.value = '';
  };

  const handleStageKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      openFilePicker();
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!scanning) setDragging(true);
  };

  const handleDragLeave = () => {
    setDragging(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (!scanning) {
      loadFile(event.dataTransfer.files?.[0]);
    }
  };

  const runLiveAnalysis = async () => {
    if (!selectedFile) {
      setApiError('Please select or drop a retinal image before running live analysis.');
      return;
    }

    setScanning(true);
    setApiError(null);
    setDisplayedOutcome(null);
    setLiveResult(null);
    setActiveStep(0);

    if (scanTimerRef.current !== null) {
      window.clearInterval(scanTimerRef.current);
    }

    let step = 0;
    scanTimerRef.current = window.setInterval(() => {
      step = Math.min(step + 1, ANALYSIS_STEPS.length - 1);
      setActiveStep(step);
    }, 550);

    try {
      const result = await analyzeRetinalImage(selectedFile, analysisType);
      if (scanTimerRef.current !== null) {
        window.clearInterval(scanTimerRef.current);
        scanTimerRef.current = null;
      }
      setActiveStep(ANALYSIS_STEPS.length);
      setLiveResult(result);
      void loadHistory();
    } catch (err) {
      if (scanTimerRef.current !== null) {
        window.clearInterval(scanTimerRef.current);
        scanTimerRef.current = null;
      }
      setActiveStep(-1);
      setApiError(
        err instanceof Error
          ? err.message
          : 'Failed to connect to the RetinaScreen backend.',
      );
    } finally {
      setScanning(false);
    }
  };

  const runDemoAnalysis = () => {
    if (scanTimerRef.current !== null) {
      window.clearInterval(scanTimerRef.current);
    }

    const outcomeToDisplay = selectedOutcome;
    setDisplayedOutcome(null);
    setLiveResult(null);
    setApiError(null);
    setScanning(true);
    setActiveStep(0);

    let step = 0;
    scanTimerRef.current = window.setInterval(() => {
      step += 1;
      setActiveStep(step);

      if (step >= ANALYSIS_STEPS.length) {
        if (scanTimerRef.current !== null) {
          window.clearInterval(scanTimerRef.current);
          scanTimerRef.current = null;
        }
        setScanning(false);
        setDisplayedOutcome(outcomeToDisplay);
      }
    }, 700);
  };

  const handleAnalyse = () => {
    if (!imageLoaded || scanning) return;
    if (mode === 'live') {
      void runLiveAnalysis();
    } else {
      runDemoAnalysis();
    }
  };

  const handleReset = () => {
    setDisplayedOutcome(null);
    setLiveResult(null);
    setApiError(null);
    setActiveStep(-1);
    sectionRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const currentResult = displayedOutcome ? DEMO_RESULTS[displayedOutcome] : null;
  const currentBanner = displayedOutcome ? OUTCOME_COPY[displayedOutcome] : null;
  const liveBannerKind: OutcomeKind =
    liveResult?.decision === 'Retake image'
      ? 'retake'
      : liveResult && liveResult.predictedClass !== 0
        ? 'refer'
        : 'clear';

  return (
    <section id="try" ref={sectionRef}>
      <div className="wrap">
        <div ref={revealRef} className={`rv ${visible ? 'in' : ''}`}>
          <div className="try-top">
            <svg
              width="44"
              height="44"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M12 4v14M6 12l6 6 6-6" />
            </svg>
            <div>
              <h2 className="sec-h">Add a retinal fundus image</h2>
              <p className="sec-p" style={{ marginTop: '4px' }}>
                Drop the photo in the circle to run the 3-Task Pipeline (Quality, Referable DR, and DME).
              </p>
            </div>
          </div>

          <div className="grid">
            <div className="card">
              <h2>Fundus image</h2>
              <div
                className={`stage${imageLoaded ? ' has' : ''}${dragging ? ' drag' : ''}${
                  scanning ? ' scanning' : ''
                }`}
                tabIndex={0}
                role="button"
                aria-label="Choose a UWF fundus image"
                onClick={openFilePicker}
                onKeyDown={handleStageKeyDown}
                onDragOver={handleDragOver}
                onDragEnter={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
              >
                <canvas ref={stageCanvasRef} width={CANVAS_SIZE} height={CANVAS_SIZE} />
                <div className="hint">
                  <b>Drop a UWF image here</b>
                  or click to choose a file. JPG or PNG.
                </div>
                <div className="sweep" aria-hidden="true" />
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                hidden
                onChange={handleFileChange}
              />
              <div className="row">
                <button type="button" onClick={openFilePicker} disabled={scanning}>
                  Choose image
                </button>
                <button type="button" onClick={() => void handleUseSample()} disabled={scanning}>
                  Use sample image
                </button>
              </div>
            </div>

            <div className="card">
              <h2>Analysis</h2>
              <ol className="steps">
                {ANALYSIS_STEPS.map((step, index) => {
                  const stateClass =
                    activeStep > index ? 'done' : activeStep === index ? 'on' : '';
                  return (
                    <li key={step.title} className={stateClass}>
                      <span className="dot" aria-hidden="true">
                        {activeStep > index ? '✓' : ''}
                      </span>
                      <div>
                        {step.title}
                        <small>{step.subtitle}</small>
                      </div>
                    </li>
                  );
                })}
              </ol>

              <fieldset>
                <legend>Screening mode</legend>
                <div className="seg">
                  <label>
                    <input
                      type="radio"
                      name="mode"
                      value="live"
                      checked={mode === 'live'}
                      onChange={() => {
                        setMode('live');
                        setApiError(null);
                      }}
                    />
                    <span>Live Backend</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      name="mode"
                      value="demo"
                      checked={mode === 'demo'}
                      onChange={() => {
                        setMode('demo');
                        setApiError(null);
                      }}
                    />
                    <span>Demo Simulation</span>
                  </label>
                </div>
              </fieldset>

              {mode === 'live' ? (
                <fieldset>
                  <legend>Analysis pipeline</legend>
                  <div className="seg">
                    <label>
                      <input
                        type="radio"
                        name="analysisType"
                        value="DETAILED_PIPELINE"
                        checked={analysisType === 'DETAILED_PIPELINE'}
                        onChange={() => setAnalysisType('DETAILED_PIPELINE')}
                      />
                      <span>3-Task Pipeline (Quality + DR + DME)</span>
                    </label>
                  </div>
                </fieldset>
              ) : (
                <fieldset>
                  <legend>Demo result to show (results are simulated)</legend>
                  <div className="seg">
                    {OUTCOME_OPTIONS.map((option) => (
                      <label key={option.value}>
                        <input
                          type="radio"
                          name="out"
                          value={option.value}
                          checked={selectedOutcome === option.value}
                          onChange={() => setSelectedOutcome(option.value)}
                        />
                        <span>{option.label}</span>
                      </label>
                    ))}
                  </div>
                </fieldset>
              )}

              {apiError && (
                <div className="api-error" role="alert">
                  {apiError}
                </div>
              )}

              <button
                type="button"
                className="primary"
                style={{ width: '100%' }}
                disabled={!imageLoaded || scanning}
                onClick={handleAnalyse}
              >
                {scanning ? 'Analysing…' : 'Analyse image'}
              </button>
            </div>
          </div>

          <div
            ref={resultsRef}
            id="results"
            className={`results${hasResult ? ' show' : ''}`}
            aria-live="polite"
          >
            {liveResult && (() => {
              const display = formatClassDisplay(
                liveResult.analysisType,
                liveResult.predictedClass,
                liveResult.predictedLabel,
              );
              const probabilityEntries = liveResult.classProbabilities
                ? Object.entries(liveResult.classProbabilities).sort(
                    ([a], [b]) => Number(a) - Number(b),
                  )
                : [];

              const severityEntries = liveResult.drSeverityProbabilities
                ? Object.entries(liveResult.drSeverityProbabilities).sort(
                    ([a], [b]) => Number(a) - Number(b),
                  )
                : [];
              const drIsPositive = liveResult.drPositive ?? liveResult.rdrPositive ?? false;
              const drConf =
                liveResult.rdrProb !== null && liveResult.rdrProb !== undefined
                  ? liveResult.rdrPositive
                    ? liveResult.rdrProb
                    : 1 - liveResult.rdrProb
                  : null;
              const dmeConf =
                liveResult.dmeProb !== null && liveResult.dmeProb !== undefined
                  ? liveResult.dmePositive
                    ? liveResult.dmeProb
                    : 1 - liveResult.dmeProb
                  : null;
              const qualityPct = Math.round(
                (liveResult.qualityIsGood
                  ? (liveResult.qualityGoodProb ?? 0.5)
                  : 1 - (liveResult.qualityGoodProb ?? 0.5)) * 100,
              );

              return (
                <>
                  <div className={`banner ${liveBannerKind}`}>
                    <h2>
                      {liveResult.decision ? liveResult.decision : `${liveResult.analysisType} Prediction: ${display.title}`}
                    </h2>
                    <p>
                      {liveResult.decision
                        ? liveResult.qualityIsGood
                          ? `DR: ${drIsPositive ? `Positive (Class ${liveResult.drClass ?? '-'} — ${liveResult.drClassLabel ?? 'Referable DR'}, Severity: ${liveResult.drSeverity ?? 'Referable'})` : 'Negative (Class 0 — No apparent DR)'} · DME: ${liveResult.dmePositive ? 'Positive' : 'Negative'} · Image: ${liveResult.imageName}`
                          : `Bad image quality (${qualityPct}% confidence) — Please upload a clearer retinal image · Image: ${liveResult.imageName}`
                        : `${display.classMeta} · Confidence ${formatPercent(liveResult.confidence)} · Image: ${liveResult.imageName}`}
                    </p>
                  </div>

                  <div className="res">
                    {liveResult.decision ? (
                      <>
                        <div className="card">
                          <div className="card-top">
                            <div className="k">Task 1: Image quality</div>
                            <span className={`status-pill ${liveResult.qualityIsGood ? 'neg' : 'warn'}`}>
                              {liveResult.qualityIsGood ? 'Good' : 'Retake'}
                            </span>
                          </div>
                          <div className="v">
                            {liveResult.qualityIsGood ? 'Good quality' : 'Bad quality'}
                          </div>
                          <div className="bar">
                            <i style={{ width: animateBars ? `${qualityPct}%` : '0%' }} />
                          </div>
                          <div className="c">Confidence {qualityPct}%</div>
                        </div>

                        {liveResult.qualityIsGood && drConf !== null ? (
                          <div className="card">
                            <div className="card-top">
                              <div className="k">Task 2: Diabetic Retinopathy (DR)</div>
                              <span
                                className={`status-pill ${
                                  drIsPositive
                                    ? liveResult.rdrPositive
                                      ? 'pos'
                                      : 'warn'
                                    : 'neg'
                                }`}
                              >
                                {drIsPositive ? 'Positive' : 'Negative'}
                              </span>
                            </div>
                            <div className="v">{drIsPositive ? 'DR Positive' : 'DR Negative'}</div>
                            <div className="detail-meta">
                              <div>
                                <strong>Class:</strong>{' '}
                                {liveResult.drClass !== null && liveResult.drClass !== undefined
                                  ? `Class ${liveResult.drClass} — ${liveResult.drClassLabel ?? ''}`
                                  : liveResult.rdrPositive
                                    ? 'Referable DR'
                                    : 'Non-referable'}
                              </div>
                              <div>
                                <strong>Severity:</strong>{' '}
                                {liveResult.drSeverity ??
                                  (liveResult.rdrPositive ? 'Referable (Moderate+)' : 'None (Normal)')}
                              </div>
                            </div>
                            <div className="bar">
                              <i
                                style={{
                                  width: animateBars ? `${Math.round(drConf * 100)}%` : '0%',
                                }}
                              />
                            </div>
                            <div className="c">
                              {liveResult.rdrPositive
                                ? `Referable DR probability: ${formatPercent(liveResult.rdrProb ?? 0)}`
                                : `Non-referable probability: ${formatPercent(1 - (liveResult.rdrProb ?? 0))}`}
                            </div>
                          </div>
                        ) : (
                          <MetricCard title="Task 2: Diabetic Retinopathy (DR)" metric={null} animateBars={animateBars} />
                        )}

                        {liveResult.qualityIsGood && dmeConf !== null ? (
                          <div className="card">
                            <div className="card-top">
                              <div className="k">Task 3: Diabetic Macular Edema (DME)</div>
                              <span className={`status-pill ${liveResult.dmePositive ? 'pos' : 'neg'}`}>
                                {liveResult.dmePositive ? 'Positive' : 'Negative'}
                              </span>
                            </div>
                            <div className="v">
                              {liveResult.dmePositive ? 'DME Positive' : 'DME Negative'}
                            </div>
                            <div className="detail-meta">
                              <div>
                                <strong>Status:</strong>{' '}
                                {liveResult.dmePositive
                                  ? 'Macular edema detected'
                                  : 'No macular edema detected'}
                              </div>
                            </div>
                            <div className="bar">
                              <i
                                style={{
                                  width: animateBars ? `${Math.round(dmeConf * 100)}%` : '0%',
                                }}
                              />
                            </div>
                            <div className="c">
                              {liveResult.dmePositive
                                ? `DME probability: ${formatPercent(liveResult.dmeProb ?? 0)}`
                                : `No-DME confidence: ${formatPercent(1 - (liveResult.dmeProb ?? 0))}`}
                            </div>
                          </div>
                        ) : (
                          <MetricCard title="Task 3: Diabetic Macular Edema (DME)" metric={null} animateBars={animateBars} />
                        )}
                      </>
                    ) : (
                      <>
                        <div className="card">
                          <div className="k">Predicted outcome</div>
                          <div className="v">{display.title}</div>
                          <div className="c">
                            {display.classMeta} ({liveResult.analysisType})
                          </div>
                        </div>
                        <MetricCard
                          title="Prediction confidence"
                          metric={[formatPercent(liveResult.confidence), liveResult.confidence]}
                          animateBars={animateBars}
                        />
                        <div className="card">
                          <div className="k">Saved record</div>
                          <div className="v" style={{ fontSize: '18px', wordBreak: 'break-all' }}>
                            {liveResult.id}
                          </div>
                          <div className="c">
                            {new Date(liveResult.predictionDate).toLocaleString()}
                          </div>
                        </div>
                      </>
                    )}
                  </div>

                  {severityEntries.length > 0 && (
                    <div className="card" style={{ marginTop: '20px' }}>
                      <h2>
                        DR Severity Stage Breakdown
                        {liveResult.drStagingSource ? ` (${liveResult.drStagingSource})` : ''}
                      </h2>
                      <div className="prob-list">
                        {severityEntries.map(([classKey, prob]) => {
                          const isPredicted = Number(classKey) === liveResult.drClass;
                          const stage = DR_SEVERITY_STAGES[classKey];
                          return (
                            <div
                              key={classKey}
                              className={`prob-row${isPredicted ? ' active' : ''}`}
                            >
                              <div className="prob-name">
                                Class {classKey}: {stage?.label ?? `Class ${classKey}`}
                                {stage && <small>({stage.severity})</small>}
                              </div>
                              <div className="bar">
                                <i
                                  style={{
                                    width: animateBars ? `${Math.max(0, Math.min(100, prob * 100))}%` : '0%',
                                  }}
                                />
                              </div>
                              <div className="prob-pct">{formatPercent(prob)}</div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {probabilityEntries.length > 0 && (
                    <div className="card" style={{ marginTop: '20px' }}>
                      <h2>
                        {liveResult.decision
                          ? 'Pipeline Decision Probabilities'
                          : `Class probabilities (${liveResult.analysisType})`}
                      </h2>
                      <div className="prob-list">
                        {probabilityEntries.map(([classKey, prob]) => {
                          const isPredicted = Number(classKey) === liveResult.predictedClass;
                          const label = formatProbabilityClassName(
                            liveResult.analysisType,
                            classKey,
                          );
                          return (
                            <div
                              key={classKey}
                              className={`prob-row${isPredicted ? ' active' : ''}`}
                            >
                              <div className="prob-name">
                                {label}
                                {label !== `Class ${classKey}` && <small>(Class {classKey})</small>}
                              </div>
                              <div className="bar">
                                <i
                                  style={{
                                    width: animateBars ? `${Math.max(0, Math.min(100, prob * 100))}%` : '0%',
                                  }}
                                />
                              </div>
                              <div className="prob-pct">{formatPercent(prob)}</div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </>
              );
            })()}

            {displayedOutcome && currentBanner && currentResult && (
              <>
                <div className={`banner ${displayedOutcome}`}>
                  <h2>{currentBanner.title}</h2>
                  <p>{currentBanner.description}</p>
                </div>

                <div className="res">
                  <MetricCard
                    title="Image quality"
                    metric={currentResult.q}
                    animateBars={animateBars}
                  />
                  <MetricCard
                    title="Referable DR"
                    metric={currentResult.dr}
                    animateBars={animateBars}
                  />
                  <MetricCard
                    title="Macular edema"
                    metric={currentResult.dme}
                    animateBars={animateBars}
                  />
                </div>
              </>
            )}

            {((displayedOutcome && displayedOutcome !== 'retake') ||
              (liveResult !== null && liveResult.decision !== 'Retake image')) && (
              <div className="card" style={{ marginTop: '20px' }}>
                <h2>Where the model looked</h2>
                {liveResult ? (
                  <p className="sec-p" style={{ marginTop: '-8px', marginBottom: '16px', fontSize: '14px' }}>
                    {liveResult.gradcamImage
                      ? `Grad-CAM (${liveResult.gradcamLayer ?? 'features[-1]'}) for ${liveResult.analysisType} predicted class ${liveResult.gradcamTargetClass ?? liveResult.predictedClass} (${liveResult.predictedLabel}).`
                      : 'Grad-CAM heatmap was not returned for this prediction.'}
                  </p>
                ) : (
                  <p className="sec-p" style={{ marginTop: '-8px', marginBottom: '16px', fontSize: '14px' }}>
                    Simulated demo overlay (switch to Live Backend for real PyTorch Grad-CAM).
                  </p>
                )}
                <div className="pair">
                  <figure>
                    <div className="disc">
                      <canvas
                        ref={originalCamCanvasRef}
                        width={CANVAS_SIZE}
                        height={CANVAS_SIZE}
                      />
                    </div>
                    <figcaption>Original</figcaption>
                  </figure>
                  <figure>
                    <div className="disc">
                      <canvas
                        ref={overlayBaseCanvasRef}
                        width={CANVAS_SIZE}
                        height={CANVAS_SIZE}
                      />
                      <canvas
                        ref={heatmapCanvasRef}
                        width={CANVAS_SIZE}
                        height={CANVAS_SIZE}
                        style={{ opacity: heatmapOpacity / 100 }}
                      />
                    </div>
                    <figcaption>Grad-CAM overlay</figcaption>
                  </figure>
                </div>
                <div className="ctl">
                  <label htmlFor="alpha">Heatmap</label>
                  <input
                    id="alpha"
                    type="range"
                    min={0}
                    max={100}
                    value={heatmapOpacity}
                    onChange={(event) => setHeatmapOpacity(Number(event.target.value))}
                  />
                  <span>{heatmapOpacity}%</span>
                </div>
                <div className="legend">
                  Low
                  <i aria-hidden="true" />
                  High attention
                </div>
              </div>
            )}

            {hasResult && (
              <div className="row">
                <button type="button" onClick={handleReset}>
                  Analyse another image
                </button>
              </div>
            )}
          </div>

          <div className="card history-card">
            <div className="history-head">
              <h2>Recent screenings</h2>
              <button
                type="button"
                onClick={() => void loadHistory()}
                disabled={historyLoading}
              >
                {historyLoading ? 'Refreshing…' : 'Refresh'}
              </button>
            </div>
            {historyError ? (
              <p className="history-note">
                Backend history unavailable ({historyError}). Start Spring Boot &amp; MongoDB to
                view saved predictions.
              </p>
            ) : history.length === 0 ? (
              <p className="history-note">
                No saved predictions yet. Run an analysis in Live Backend mode to store results in
                MongoDB.
              </p>
            ) : (
              <div className="history-table-wrap">
                <table className="history-table">
                  <thead>
                    <tr>
                      <th>Image</th>
                      <th>Type</th>
                      <th>Predicted Label</th>
                      <th>Class</th>
                      <th>Confidence</th>
                      <th>Date</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history.map((item) => {
                      const display = formatClassDisplay(
                        item.analysisType,
                        item.predictedClass,
                        item.predictedLabel,
                      );
                      return (
                        <tr key={item.id}>
                          <td>{item.imageName}</td>
                          <td>{item.analysisType}</td>
                          <td>{display.title}</td>
                          <td>
                            <span className="pill-class">{item.predictedClass}</span>
                          </td>
                          <td>{formatPercent(item.confidence)}</td>
                          <td>{new Date(item.predictionDate).toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
