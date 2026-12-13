import {useMemo, useState} from 'react';
import {
  BarChart3,
  Check,
  Code2,
  Copy,
  Download,
  FileText,
  RefreshCw,
  SlidersHorizontal,
} from 'lucide-react';
import pythonScriptSource from '../calibrated_probability_model.py?raw';
import academicReportSource from '../academic_report.md?raw';
import {
  CalibrationMethod,
  ModelEvaluation,
  ModelName,
  computeThresholdImpact,
  runCalibrationExperiment,
} from './calibrationEngine';

type TabKey = 'lab' | 'python' | 'report';

const METHOD_COLORS: Record<CalibrationMethod, string> = {
  Uncalibrated: '#D95F02',
  'Platt Scaling': '#1B9E77',
  'Isotonic Regression': '#386CB0',
};

const METHOD_DASH: Record<CalibrationMethod, string> = {
  Uncalibrated: '6 4',
  'Platt Scaling': '',
  'Isotonic Regression': '2 3',
};

const ALL_MODELS: ModelName[] = [
  'Logistic Regression',
  'Random Forest (Bagged Trees)',
  'Gradient Boosting',
];

const ALL_METHODS: CalibrationMethod[] = [
  'Uncalibrated',
  'Platt Scaling',
  'Isotonic Regression',
];

function downloadTextFile(filename: string, content: string, mime = 'text/plain') {
  const blob = new Blob([content], {type: `${mime};charset=utf-8`});
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}

interface ReliabilityChartProps {
  evaluations: ModelEvaluation[];
  modelName: ModelName;
}

function ReliabilityDiagramChart({evaluations, modelName}: ReliabilityChartProps) {
  const [hoveredPoint, setHoveredPoint] = useState<{
    method: CalibrationMethod;
    binIdx: number;
    x: number;
    y: number;
    count: number;
  } | null>(null);

  const width = 460;
  const height = 360;
  const pad = {top: 20, right: 20, bottom: 44, left: 50};
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const toX = (v: number) => pad.left + v * plotW;
  const toY = (v: number) => pad.top + (1 - v) * plotH;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto select-none"
        role="img"
        aria-label={`Reliability diagram for ${modelName}`}
      >
        {/* Grid lines */}
        {ticks.map((t) => (
          <g key={`grid-${t}`}>
            <line
              x1={toX(0)}
              y1={toY(t)}
              x2={toX(1)}
              y2={toY(t)}
              stroke="#E2E8F0"
              strokeDasharray="3 3"
            />
            <line
              x1={toX(t)}
              y1={toY(0)}
              x2={toX(t)}
              y2={toY(1)}
              stroke="#E2E8F0"
              strokeDasharray="3 3"
            />
            <text
              x={toX(t)}
              y={height - 18}
              textAnchor="middle"
              className="fill-slate-500 text-[10px]"
            >
              {t.toFixed(1)}
            </text>
            <text
              x={pad.left - 8}
              y={toY(t) + 3}
              textAnchor="end"
              className="fill-slate-500 text-[10px]"
            >
              {t.toFixed(1)}
            </text>
          </g>
        ))}

        {/* Axes */}
        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(1)}
          y2={toY(0)}
          stroke="#475569"
          strokeWidth={1.2}
        />
        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(0)}
          y2={toY(1)}
          stroke="#475569"
          strokeWidth={1.2}
        />

        {/* Axis labels */}
        <text
          x={pad.left + plotW / 2}
          y={height - 3}
          textAnchor="middle"
          className="fill-slate-700 text-[11px] font-medium"
        >
          Mean Predicted Probability
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-700 text-[11px] font-medium"
        >
          Observed Empirical Frequency
        </text>

        {/* Perfect calibration diagonal */}
        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(1)}
          y2={toY(1)}
          stroke="#1E293B"
          strokeWidth={1.4}
          strokeDasharray="4 4"
        />

        {/* Curves */}
        {evaluations.map((ev) => {
          const validBins = ev.bins.filter(
            (b) => b.meanPredicted !== null && b.empiricalRate !== null
          );
          const pathData = validBins
            .map((b, idx) => {
              const cmd = idx === 0 ? 'M' : 'L';
              return `${cmd} ${toX(b.meanPredicted!).toFixed(2)} ${toY(b.empiricalRate!).toFixed(2)}`;
            })
            .join(' ');

          return (
            <g key={ev.method}>
              <path
                d={pathData}
                fill="none"
                stroke={METHOD_COLORS[ev.method]}
                strokeWidth={2.2}
                strokeDasharray={METHOD_DASH[ev.method]}
              />
              {validBins.map((b) => (
                <circle
                  key={`${ev.method}-${b.binIndex}`}
                  cx={toX(b.meanPredicted!)}
                  cy={toY(b.empiricalRate!)}
                  r={4.2}
                  fill={METHOD_COLORS[ev.method]}
                  stroke="#FFFFFF"
                  strokeWidth={1.2}
                  className="cursor-pointer"
                  onMouseEnter={() =>
                    setHoveredPoint({
                      method: ev.method,
                      binIdx: b.binIndex,
                      x: b.meanPredicted!,
                      y: b.empiricalRate!,
                      count: b.count,
                    })
                  }
                  onMouseLeave={() => setHoveredPoint(null)}
                />
              ))}
            </g>
          );
        })}
      </svg>

      {hoveredPoint && (
        <div className="mt-2 rounded border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-700 flex items-center justify-between">
          <span className="font-medium" style={{color: METHOD_COLORS[hoveredPoint.method]}}>
            {hoveredPoint.method} (Bin {hoveredPoint.binIdx + 1})
          </span>
          <span className="tabular-nums">
            Pred: <strong>{(hoveredPoint.x * 100).toFixed(1)}%</strong> · Obs:{' '}
            <strong>{(hoveredPoint.y * 100).toFixed(1)}%</strong> · n={hoveredPoint.count}
          </span>
        </div>
      )}
    </div>
  );
}

interface HistogramChartProps {
  evaluations: ModelEvaluation[];
}

function ProbabilityHistogramChart({evaluations}: HistogramChartProps) {
  const width = 460;
  const height = 220;
  const pad = {top: 16, right: 20, bottom: 40, left: 50};
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxCount = Math.max(
    10,
    ...evaluations.flatMap((ev) => ev.bins.map((b) => b.count))
  );
  const yMax = Math.ceil(maxCount / 50) * 50;

  const toX = (v: number) => pad.left + v * plotW;
  const toY = (c: number) => pad.top + plotH - (c / yMax) * plotH;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-auto select-none"
      role="img"
      aria-label="Predicted probability distribution histogram"
    >
      {[0, 0.5, 1].map((frac) => {
        const val = Math.round(yMax * frac);
        return (
          <g key={`hgrid-${frac}`}>
            <line
              x1={pad.left}
              y1={toY(val)}
              x2={width - pad.right}
              y2={toY(val)}
              stroke="#E2E8F0"
              strokeDasharray="3 3"
            />
            <text
              x={pad.left - 8}
              y={toY(val) + 3}
              textAnchor="end"
              className="fill-slate-500 text-[10px]"
            >
              {val}
            </text>
          </g>
        );
      })}

      {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => (
        <text
          key={`hx-${t}`}
          x={toX(t)}
          y={height - 18}
          textAnchor="middle"
          className="fill-slate-500 text-[10px]"
        >
          {t.toFixed(1)}
        </text>
      ))}

      <line
        x1={pad.left}
        y1={pad.top + plotH}
        x2={width - pad.right}
        y2={pad.top + plotH}
        stroke="#475569"
        strokeWidth={1.2}
      />
      <line
        x1={pad.left}
        y1={pad.top}
        x2={pad.left}
        y2={pad.top + plotH}
        stroke="#475569"
        strokeWidth={1.2}
      />

      <text
        x={pad.left + plotW / 2}
        y={height - 3}
        textAnchor="middle"
        className="fill-slate-700 text-[11px] font-medium"
      >
        Predicted Probability Bin
      </text>
      <text
        x={14}
        y={pad.top + plotH / 2}
        textAnchor="middle"
        transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        className="fill-slate-700 text-[11px] font-medium"
      >
        Sample Count
      </text>

      {evaluations.map((ev) => {
        const points = ev.bins.map((b) => {
          const x = toX(b.center);
          const y = toY(b.count);
          return `${x.toFixed(2)},${y.toFixed(2)}`;
        });
        return (
          <polyline
            key={`hist-${ev.method}`}
            points={points.join(' ')}
            fill="none"
            stroke={METHOD_COLORS[ev.method]}
            strokeWidth={2}
            strokeDasharray={METHOD_DASH[ev.method]}
          />
        );
      })}
    </svg>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('lab');
  const [selectedModel, setSelectedModel] = useState<ModelName>(
    'Random Forest (Bagged Trees)'
  );
  const [seed, setSeed] = useState<number>(42);
  const [noiseLevel, setNoiseLevel] = useState<number>(0.15);
  const [threshold, setThreshold] = useState<number>(0.7);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const experiment = useMemo(
    () => runCalibrationExperiment(seed, noiseLevel),
    [seed, noiseLevel]
  );

  const modelEvaluations = useMemo(
    () => experiment.evaluations.filter((e) => e.model === selectedModel),
    [experiment, selectedModel]
  );

  const thresholdRows = useMemo(
    () => computeThresholdImpact(experiment, threshold),
    [experiment, threshold]
  );

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Clipboard fallback ignored if blocked by iframe policy
    }
  };

  return (
    <div className="min-h-screen bg-[#F7F7F5] text-slate-900">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-6xl px-4 py-4 sm:px-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Probability Calibration &amp; Risk Scoring
            </p>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">
              Calibrated Probability Scoring Workbench
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() =>
                downloadTextFile(
                  'calibrated_probability_model.py',
                  pythonScriptSource,
                  'text/x-python'
                )
              }
              className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              Download .py Script
            </button>
            <button
              type="button"
              onClick={() =>
                downloadTextFile(
                  'academic_report.md',
                  academicReportSource,
                  'text/markdown'
                )
              }
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              Download Report
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto max-w-6xl px-4 sm:px-6 flex gap-6 border-t border-slate-100">
          <button
            type="button"
            onClick={() => setActiveTab('lab')}
            className={`inline-flex items-center gap-2 py-3 text-sm font-medium border-b-2 transition-colors cursor-pointer ${
              activeTab === 'lab'
                ? 'border-slate-900 text-slate-900'
                : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}
          >
            <BarChart3 className="h-4 w-4" />
            Interactive Calibration Lab
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('python')}
            className={`inline-flex items-center gap-2 py-3 text-sm font-medium border-b-2 transition-colors cursor-pointer ${
              activeTab === 'python'
                ? 'border-slate-900 text-slate-900'
                : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}
          >
            <Code2 className="h-4 w-4" />
            Submission Python Script
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('report')}
            className={`inline-flex items-center gap-2 py-3 text-sm font-medium border-b-2 transition-colors cursor-pointer ${
              activeTab === 'report'
                ? 'border-slate-900 text-slate-900'
                : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}
          >
            <FileText className="h-4 w-4" />
            Academic Report
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 space-y-6">
        {activeTab === 'lab' && (
          <>
            {/* Experiment Controls */}
            <section className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 mr-1">
                    Inspect Model:
                  </span>
                  {ALL_MODELS.map((model) => (
                    <button
                      key={model}
                      type="button"
                      onClick={() => setSelectedModel(model)}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                        selectedModel === model
                          ? 'bg-slate-900 text-white'
                          : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                      }`}
                    >
                      {model}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                  <label className="flex items-center gap-2">
                    <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
                    <span>Label Noise:</span>
                    <input
                      type="range"
                      min={0}
                      max={0.6}
                      step={0.05}
                      value={noiseLevel}
                      onChange={(e) => setNoiseLevel(parseFloat(e.target.value))}
                      className="w-24 accent-slate-900"
                    />
                    <span className="tabular-nums font-medium text-slate-800 w-8">
                      {noiseLevel.toFixed(2)}
                    </span>
                  </label>

                  <button
                    type="button"
                    onClick={() => setSeed((s) => s + 1)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                  >
                    <RefreshCw className="h-3 w-3" />
                    New Split (Seed {seed})
                  </button>
                </div>
              </div>
              <p className="mt-3 text-xs text-slate-500">
                Dataset split: {experiment.nTrain} train / {experiment.nCal} calibration /{' '}
                {experiment.nTest} held-out test samples (positive base rate{' '}
                {(experiment.baseRate * 100).toFixed(1)}%). Hover any point on the
                reliability curve to inspect bin calibration error.
              </p>
            </section>

            {/* Visual Charts */}
            <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="rounded-lg border border-slate-200 bg-white p-5">
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <h2 className="text-sm font-bold text-slate-900">
                      Reliability Diagram — {selectedModel}
                    </h2>
                    <p className="text-xs text-slate-500">
                      Alignment between mean predicted confidence and empirical outcome rate
                    </p>
                  </div>
                </div>

                <div className="mb-3 flex flex-wrap gap-3 text-xs">
                  {modelEvaluations.map((ev) => (
                    <span key={ev.method} className="inline-flex items-center gap-1.5">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{backgroundColor: METHOD_COLORS[ev.method]}}
                      />
                      <span className="font-medium text-slate-700">{ev.method}</span>
                      <span className="tabular-nums text-slate-500">
                        (ECE {ev.ece.toFixed(4)})
                      </span>
                    </span>
                  ))}
                </div>

                <ReliabilityDiagramChart
                  evaluations={modelEvaluations}
                  modelName={selectedModel}
                />
              </div>

              <div className="rounded-lg border border-slate-200 bg-white p-5 flex flex-col justify-between">
                <div>
                  <h2 className="text-sm font-bold text-slate-900">
                    Predicted Probability Distribution
                  </h2>
                  <p className="text-xs text-slate-500 mb-4">
                    Spread of test predictions across 10 uniform bins (0.0 to 1.0)
                  </p>
                  <ProbabilityHistogramChart evaluations={modelEvaluations} />
                </div>

                <div className="mt-4 rounded-md border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700 space-y-1.5">
                  <p className="font-semibold text-slate-900">
                    Diagnostic Reading ({selectedModel})
                  </p>
                  {selectedModel === 'Random Forest (Bagged Trees)' && (
                    <p>
                      Bagged decision trees pull probabilities inward toward the base rate,
                      creating an S-shaped reliability curve. Platt Scaling and Isotonic
                      Regression restore confidence calibration at the tails.
                    </p>
                  )}
                  {selectedModel === 'Logistic Regression' && (
                    <p>
                      Logistic Regression optimizes cross-entropy directly and stays close
                      to the y = x diagonal before post-hoc calibration.
                    </p>
                  )}
                  {selectedModel === 'Gradient Boosting' && (
                    <p>
                      Additive boosting in log-odds space sharpens confidence toward 0 and 1.
                      Post-hoc calibration corrects tail over-confidence without altering
                      ROC-AUC ranking.
                    </p>
                  )}
                </div>
              </div>
            </section>

            {/* Full Quantitative Metrics Table */}
            <section className="rounded-lg border border-slate-200 bg-white overflow-hidden">
              <div className="border-b border-slate-200 px-5 py-3.5">
                <h2 className="text-sm font-bold text-slate-900">
                  Quantitative Calibration &amp; Scoring Rule Evaluation
                </h2>
                <p className="text-xs text-slate-500">
                  Lower ECE, MCE, Brier Score, and Log Loss indicate better probability
                  accuracy; ROC-AUC confirms ranking preservation.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="px-4 py-2.5 font-semibold">Model</th>
                      <th className="px-4 py-2.5 font-semibold">Calibration</th>
                      <th className="px-4 py-2.5 font-semibold text-right">ECE</th>
                      <th className="px-4 py-2.5 font-semibold text-right">MCE</th>
                      <th className="px-4 py-2.5 font-semibold text-right">Brier Score</th>
                      <th className="px-4 py-2.5 font-semibold text-right">Log Loss</th>
                      <th className="px-4 py-2.5 font-semibold text-right">ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {ALL_MODELS.flatMap((model) => {
                      const rows = experiment.evaluations.filter(
                        (e) => e.model === model
                      );
                      const bestEce = Math.min(...rows.map((r) => r.ece));
                      return rows.map((row) => {
                        const isBest = Math.abs(row.ece - bestEce) < 1e-9;
                        return (
                          <tr
                            key={`${row.model}-${row.method}`}
                            className={
                              row.model === selectedModel ? 'bg-slate-50/70' : 'bg-white'
                            }
                          >
                            <td className="px-4 py-2.5 font-medium text-slate-900">
                              {row.model}
                            </td>
                            <td className="px-4 py-2.5">
                              <span className="inline-flex items-center gap-1.5">
                                <span
                                  className="h-2 w-2 rounded-full"
                                  style={{backgroundColor: METHOD_COLORS[row.method]}}
                                />
                                {row.method}
                              </span>
                            </td>
                            <td
                              className={`px-4 py-2.5 text-right ${
                                isBest
                                  ? 'font-bold text-emerald-700'
                                  : 'text-slate-700'
                              }`}
                            >
                              {row.ece.toFixed(4)}
                            </td>
                            <td className="px-4 py-2.5 text-right text-slate-700">
                              {row.mce.toFixed(4)}
                            </td>
                            <td className="px-4 py-2.5 text-right text-slate-700">
                              {row.brier.toFixed(4)}
                            </td>
                            <td className="px-4 py-2.5 text-right text-slate-700">
                              {row.logLoss.toFixed(4)}
                            </td>
                            <td className="px-4 py-2.5 text-right text-slate-700">
                              {row.rocAuc.toFixed(4)}
                            </td>
                          </tr>
                        );
                      });
                    })}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Decision Threshold Simulator */}
            <section className="rounded-lg border border-slate-200 bg-white overflow-hidden">
              <div className="border-b border-slate-200 px-5 py-3.5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h2 className="text-sm font-bold text-slate-900">
                    Real-World Decision Threshold Analysis (p &ge; {threshold.toFixed(2)})
                  </h2>
                  <p className="text-xs text-slate-500">
                    Verifies whether cases flagged above an operational risk cutoff match
                    their predicted likelihood.
                  </p>
                </div>
                <label className="flex items-center gap-2.5 text-xs text-slate-700">
                  <span>Action Threshold:</span>
                  <input
                    type="range"
                    min={0.5}
                    max={0.85}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => setThreshold(parseFloat(e.target.value))}
                    className="w-28 accent-slate-900"
                  />
                  <span className="tabular-nums font-bold text-slate-900 w-10">
                    {(threshold * 100).toFixed(0)}%
                  </span>
                </label>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="px-4 py-2.5 font-semibold">Model</th>
                      <th className="px-4 py-2.5 font-semibold">Calibration</th>
                      <th className="px-4 py-2.5 font-semibold text-right">
                        Flagged Cases
                      </th>
                      <th className="px-4 py-2.5 font-semibold text-right">
                        Mean Predicted Risk
                      </th>
                      <th className="px-4 py-2.5 font-semibold text-right">
                        Actual Positive Rate
                      </th>
                      <th className="px-4 py-2.5 font-semibold text-right">
                        Absolute Risk Gap
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {ALL_METHODS.length > 0 &&
                      thresholdRows.map((row) => (
                        <tr key={`thresh-${row.model}-${row.method}`}>
                          <td className="px-4 py-2.5 font-medium text-slate-900">
                            {row.model}
                          </td>
                          <td className="px-4 py-2.5 text-slate-700">{row.method}</td>
                          <td className="px-4 py-2.5 text-right text-slate-700">
                            {row.flaggedCount}
                          </td>
                          <td className="px-4 py-2.5 text-right text-slate-700">
                            {row.meanPredicted !== null
                              ? `${(row.meanPredicted * 100).toFixed(1)}%`
                              : '—'}
                          </td>
                          <td className="px-4 py-2.5 text-right text-slate-700">
                            {row.empiricalRate !== null
                              ? `${(row.empiricalRate * 100).toFixed(1)}%`
                              : '—'}
                          </td>
                          <td className="px-4 py-2.5 text-right font-medium text-slate-900">
                            {row.gap !== null ? `${(row.gap * 100).toFixed(1)}%` : '—'}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}

        {activeTab === 'python' && (
          <section className="rounded-lg border border-slate-200 bg-white overflow-hidden">
            <div className="border-b border-slate-200 px-5 py-3.5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between bg-slate-50">
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  calibrated_probability_model.py
                </h2>
                <p className="text-xs text-slate-600">
                  Run locally:{' '}
                  <code className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono text-[11px]">
                    pip install numpy pandas scikit-learn matplotlib &amp;&amp; python
                    calibrated_probability_model.py
                  </code>
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleCopy('python', pythonScriptSource)}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 cursor-pointer"
                >
                  {copiedId === 'python' ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-600" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      Copy Script
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      'calibrated_probability_model.py',
                      pythonScriptSource,
                      'text/x-python'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download .py
                </button>
              </div>
            </div>

            <div className="max-h-[72vh] overflow-auto bg-[#0F172A] p-4 text-xs font-mono text-slate-100 leading-relaxed">
              <pre className="whitespace-pre">{pythonScriptSource}</pre>
            </div>
          </section>
        )}

        {activeTab === 'report' && (
          <section className="rounded-lg border border-slate-200 bg-white overflow-hidden">
            <div className="border-b border-slate-200 px-5 py-3.5 flex items-center justify-between bg-slate-50">
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  Academic Report — Calibrated Probability Scoring
                </h2>
                <p className="text-xs text-slate-600">
                  Methodology, empirical findings, and threshold decision-making summary
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleCopy('report', academicReportSource)}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 cursor-pointer"
                >
                  {copiedId === 'report' ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-600" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      Copy Report
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      'academic_report.md',
                      academicReportSource,
                      'text/markdown'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download .md
                </button>
              </div>
            </div>

            <div className="p-6 max-w-4xl space-y-4 text-sm text-slate-700 leading-relaxed">
              {academicReportSource.split('\n\n').map((block, idx) => {
                if (block.startsWith('# ')) {
                  return (
                    <h2
                      key={idx}
                      className="text-xl font-bold text-slate-900 border-b border-slate-200 pb-2"
                    >
                      {block.replace(/^# /, '')}
                    </h2>
                  );
                }
                if (block.startsWith('## ')) {
                  return (
                    <h3 key={idx} className="text-base font-bold text-slate-900 pt-2">
                      {block.replace(/^## /, '')}
                    </h3>
                  );
                }
                if (block.startsWith('### ')) {
                  return (
                    <h4 key={idx} className="text-sm font-semibold text-slate-800">
                      {block.replace(/^### /, '')}
                    </h4>
                  );
                }
                if (block === '---') {
                  return <hr key={idx} className="border-slate-200" />;
                }
                return (
                  <p key={idx} className="whitespace-pre-line">
                    {block}
                  </p>
                );
              })}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
