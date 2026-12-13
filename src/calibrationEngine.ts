export type CalibrationMethod =
  | 'Uncalibrated'
  | 'Platt Scaling'
  | 'Isotonic Regression';

export type ModelName =
  | 'Logistic Regression'
  | 'Random Forest (Bagged Trees)'
  | 'Gradient Boosting';

export interface ReliabilityBin {
  binIndex: number;
  low: number;
  high: number;
  center: number;
  count: number;
  meanPredicted: number | null;
  empiricalRate: number | null;
}

export interface ModelEvaluation {
  model: ModelName;
  method: CalibrationMethod;
  ece: number;
  mce: number;
  brier: number;
  logLoss: number;
  rocAuc: number;
  bins: ReliabilityBin[];
  probabilities: number[];
}

export interface ThresholdStats {
  model: ModelName;
  method: CalibrationMethod;
  flaggedCount: number;
  meanPredicted: number | null;
  empiricalRate: number | null;
  gap: number | null;
}

export interface ExperimentResult {
  nTrain: number;
  nCal: number;
  nTest: number;
  baseRate: number;
  yTest: number[];
  evaluations: ModelEvaluation[];
}

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function randNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function logit(p: number): number {
  const clipped = Math.min(1 - 1e-7, Math.max(1e-7, p));
  return Math.log(clipped / (1 - clipped));
}

function generateRiskDataset(
  nSamples: number,
  seed: number,
  noiseLevel: number
): {X: number[][]; y: number[]} {
  const rng = createRng(seed);
  const X: number[][] = [];
  const y: number[] = [];

  for (let i = 0; i < nSamples; i++) {
    const f0 = randNormal(rng);
    const f1 = randNormal(rng);
    const f2 = randNormal(rng);
    const f3 = randNormal(rng);
    const f4 = randNormal(rng);
    const f5 = 0.6 * f0 + 0.5 * f1 + 0.4 * randNormal(rng);

    const linearSignal =
      1.15 * f0 -
      0.95 * f1 +
      0.75 * f2 +
      0.45 * f3 -
      0.35 * f4 +
      0.35 * (f0 * f1) -
      0.85;
    const prob = sigmoid(linearSignal / (1 + noiseLevel));
    const label = rng() < prob ? 1 : 0;

    X.push([f0, f1, f2, f3, f4, f5]);
    y.push(label);
  }

  return {X, y};
}

function fitLogisticRegression(
  X: number[][],
  y: number[],
  epochs = 160,
  lr = 0.25,
  l2 = 0.005
): (x: number[]) => number {
  const d = X[0].length;
  const weights = new Array<number>(d).fill(0);
  let bias = 0;
  const n = X.length;

  for (let ep = 0; ep < epochs; ep++) {
    const gradW = new Array<number>(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) {
        z += weights[j] * X[i][j];
      }
      const err = sigmoid(z) - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * X[i][j];
      }
    }

    bias -= (lr * gradB) / n;
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gradW[j] / n + l2 * weights[j]);
    }
  }

  return (x: number[]) => {
    let z = bias;
    for (let j = 0; j < d; j++) {
      z += weights[j] * x[j];
    }
    return sigmoid(z);
  };
}

interface TreeNode {
  feature?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  value: number;
}

function buildRegressionOrProbTree(
  X: number[][],
  targets: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeatures: number,
  rng: () => number
): TreeNode {
  const n = indices.length;
  let sum = 0;
  for (const idx of indices) sum += targets[idx];
  const meanVal = n > 0 ? sum / n : 0.5;

  if (depth >= maxDepth || n < minSamplesLeaf * 2) {
    return {value: meanVal};
  }

  const totalFeatures = X[0].length;
  const featureOrder = Array.from({length: totalFeatures}, (_, idx) => idx);
  for (let i = featureOrder.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [featureOrder[i], featureOrder[j]] = [featureOrder[j], featureOrder[i]];
  }
  const candidateFeatures = featureOrder.slice(0, maxFeatures);

  let bestFeature = -1;
  let bestThreshold = 0;
  let bestScore = Infinity;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (const feat of candidateFeatures) {
    // Sample candidate thresholds for fast training
    const sampleStep = Math.max(1, Math.floor(n / 18));
    const vals: number[] = [];
    for (let k = 0; k < n; k += sampleStep) {
      vals.push(X[indices[k]][feat]);
    }

    for (const thresh of vals) {
      const leftIdx: number[] = [];
      const rightIdx: number[] = [];
      let sumL = 0;
      let sumR = 0;

      for (const idx of indices) {
        if (X[idx][feat] <= thresh) {
          leftIdx.push(idx);
          sumL += targets[idx];
        } else {
          rightIdx.push(idx);
          sumR += targets[idx];
        }
      }

      if (leftIdx.length < minSamplesLeaf || rightIdx.length < minSamplesLeaf) {
        continue;
      }

      const meanL = sumL / leftIdx.length;
      const meanR = sumR / rightIdx.length;
      let sse = 0;
      for (const idx of leftIdx) {
        const diff = targets[idx] - meanL;
        sse += diff * diff;
      }
      for (const idx of rightIdx) {
        const diff = targets[idx] - meanR;
        sse += diff * diff;
      }

      if (sse < bestScore) {
        bestScore = sse;
        bestFeature = feat;
        bestThreshold = thresh;
        bestLeft = leftIdx;
        bestRight = rightIdx;
      }
    }
  }

  if (bestFeature === -1) {
    return {value: meanVal};
  }

  return {
    feature: bestFeature,
    threshold: bestThreshold,
    value: meanVal,
    left: buildRegressionOrProbTree(
      X,
      targets,
      bestLeft,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng
    ),
    right: buildRegressionOrProbTree(
      X,
      targets,
      bestRight,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng
    ),
  };
}

function predictTree(node: TreeNode, x: number[]): number {
  let curr = node;
  while (curr.feature !== undefined && curr.threshold !== undefined) {
    if (x[curr.feature] <= curr.threshold) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.value;
}

function fitRandomForest(
  X: number[][],
  y: number[],
  nTrees: number,
  seed: number
): (x: number[]) => number {
  const rng = createRng(seed);
  const n = X.length;
  const trees: TreeNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    const bootIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      bootIdx.push(Math.floor(rng() * n));
    }
    trees.push(
      buildRegressionOrProbTree(X, y, bootIdx, 0, 4, 8, 3, rng)
    );
  }

  return (x: number[]) => {
    let sum = 0;
    for (const tree of trees) {
      sum += predictTree(tree, x);
    }
    // Slight Laplace smoothing typical of shallow/regularized tree averaging
    return Math.min(0.999, Math.max(0.001, sum / trees.length));
  };
}

function fitGradientBoosting(
  X: number[][],
  y: number[],
  nEstimators: number,
  learningRate: number,
  seed: number
): (x: number[]) => number {
  const rng = createRng(seed);
  const n = X.length;
  const posRate = y.reduce((a, b) => a + b, 0) / n;
  const initLogOdds = logit(posRate);
  const rawPreds = new Array<number>(n).fill(initLogOdds);
  const trees: TreeNode[] = [];
  const allIndices = Array.from({length: n}, (_, idx) => idx);

  for (let m = 0; m < nEstimators; m++) {
    const residuals = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      residuals[i] = y[i] - sigmoid(rawPreds[i]);
    }
    const tree = buildRegressionOrProbTree(
      X,
      residuals,
      allIndices,
      0,
      3,
      10,
      X[0].length,
      rng
    );
    trees.push(tree);
    for (let i = 0; i < n; i++) {
      // Scale gradient step in log-odds space (gives mild overconfidence at high iterations)
      rawPreds[i] += learningRate * 3.2 * predictTree(tree, X[i]);
    }
  }

  return (x: number[]) => {
    let logOdds = initLogOdds;
    for (const tree of trees) {
      logOdds += learningRate * 3.2 * predictTree(tree, x);
    }
    return sigmoid(logOdds);
  };
}

function fitPlattScaling(
  scores: number[],
  y: number[]
): (prob: number) => number {
  // Platt (1999) target smoothing + gradient/Newton fit on logits
  const nPos = y.filter((v) => v === 1).length;
  const nNeg = y.length - nPos;
  const tPos = (nPos + 1) / (nPos + 2);
  const tNeg = 1 / (nNeg + 2);
  const targets = y.map((v) => (v === 1 ? tPos : tNeg));
  const logits = scores.map((p) => logit(p));

  let a = 1.0;
  let b = 0.0;
  const lr = 0.35;

  for (let iter = 0; iter < 300; iter++) {
    let gradA = 0;
    let gradB = 0;
    for (let i = 0; i < logits.length; i++) {
      const pred = sigmoid(a * logits[i] + b);
      const err = pred - targets[i];
      gradA += err * logits[i];
      gradB += err;
    }
    a -= (lr * gradA) / logits.length;
    b -= (lr * gradB) / logits.length;
  }

  return (prob: number) => sigmoid(a * logit(prob) + b);
}

function fitIsotonicRegression(
  scores: number[],
  y: number[]
): (prob: number) => number {
  // Pool Adjacent Violators Algorithm (PAVA)
  const pairs = scores
    .map((s, idx) => ({x: s, y: y[idx]}))
    .sort((a, b) => a.x - b.x);

  interface Block {
    sumY: number;
    weight: number;
    minX: number;
    maxX: number;
  }

  const blocks: Block[] = [];
  for (const pt of pairs) {
    blocks.push({sumY: pt.y, weight: 1, minX: pt.x, maxX: pt.x});
    while (blocks.length >= 2) {
      const last = blocks[blocks.length - 1];
      const prev = blocks[blocks.length - 2];
      if (prev.sumY / prev.weight > last.sumY / last.weight) {
        prev.sumY += last.sumY;
        prev.weight += last.weight;
        prev.maxX = last.maxX;
        blocks.pop();
      } else {
        break;
      }
    }
  }

  const xs = blocks.map((b) => 0.5 * (b.minX + b.maxX));
  const ys = blocks.map((b) => b.sumY / b.weight);

  return (prob: number) => {
    if (xs.length === 0) return prob;
    if (prob <= xs[0]) return ys[0];
    if (prob >= xs[xs.length - 1]) return ys[ys.length - 1];

    let lo = 0;
    let hi = xs.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= prob) lo = mid;
      else hi = mid;
    }
    const span = xs[hi] - xs[lo];
    if (span <= 1e-12) return ys[lo];
    const t = (prob - xs[lo]) / span;
    return ys[lo] + t * (ys[hi] - ys[lo]);
  };
}

function computeBins(
  yTrue: number[],
  yProb: number[],
  nBins = 10
): ReliabilityBin[] {
  const bins: ReliabilityBin[] = [];
  for (let m = 0; m < nBins; m++) {
    const low = m / nBins;
    const high = (m + 1) / nBins;
    let count = 0;
    let sumP = 0;
    let sumY = 0;

    for (let i = 0; i < yTrue.length; i++) {
      const p = Math.min(1, Math.max(0, yProb[i]));
      const inBin = m === 0 ? p >= low && p <= high : p > low && p <= high;
      if (inBin) {
        count++;
        sumP += p;
        sumY += yTrue[i];
      }
    }

    bins.push({
      binIndex: m,
      low,
      high,
      center: 0.5 * (low + high),
      count,
      meanPredicted: count > 0 ? sumP / count : null,
      empiricalRate: count > 0 ? sumY / count : null,
    });
  }
  return bins;
}

function computeRocAuc(yTrue: number[], yProb: number[]): number {
  const pairs = yProb
    .map((p, idx) => ({p, y: yTrue[idx]}))
    .sort((a, b) => a.p - b.p);
  const nPos = yTrue.filter((v) => v === 1).length;
  const nNeg = yTrue.length - nPos;
  if (nPos === 0 || nNeg === 0) return 0.5;

  let rankSum = 0;
  let i = 0;
  while (i < pairs.length) {
    let j = i;
    while (j < pairs.length && pairs[j].p === pairs[i].p) j++;
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      if (pairs[k].y === 1) rankSum += avgRank;
    }
    i = j;
  }

  return (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

function evaluateModel(
  model: ModelName,
  method: CalibrationMethod,
  yTrue: number[],
  yProb: number[],
  nBins = 10
): ModelEvaluation {
  const bins = computeBins(yTrue, yProb, nBins);
  const n = yTrue.length;

  let ece = 0;
  let mce = 0;
  for (const b of bins) {
    if (b.count > 0 && b.meanPredicted !== null && b.empiricalRate !== null) {
      const gap = Math.abs(b.empiricalRate - b.meanPredicted);
      ece += (b.count / n) * gap;
      if (gap > mce) mce = gap;
    }
  }

  let brier = 0;
  let logLoss = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - 1e-15, Math.max(1e-15, yProb[i]));
    brier += (p - yTrue[i]) * (p - yTrue[i]);
    logLoss -= yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p);
  }

  return {
    model,
    method,
    ece,
    mce,
    brier: brier / n,
    logLoss: logLoss / n,
    rocAuc: computeRocAuc(yTrue, yProb),
    bins,
    probabilities: yProb,
  };
}

export function runCalibrationExperiment(
  seed = 42,
  noiseLevel = 0.15
): ExperimentResult {
  const {X, y} = generateRiskDataset(2400, seed, noiseLevel);
  const nTrain = 1000;
  const nCal = 500;
  const nTest = 900;

  const XTrain = X.slice(0, nTrain);
  const yTrain = y.slice(0, nTrain);
  const XCal = X.slice(nTrain, nTrain + nCal);
  const yCal = y.slice(nTrain, nTrain + nCal);
  const XTest = X.slice(nTrain + nCal);
  const yTest = y.slice(nTrain + nCal);

  const models: Array<{name: ModelName; predict: (x: number[]) => number}> = [
    {
      name: 'Logistic Regression',
      predict: fitLogisticRegression(XTrain, yTrain),
    },
    {
      name: 'Random Forest (Bagged Trees)',
      predict: fitRandomForest(XTrain, yTrain, 45, seed + 11),
    },
    {
      name: 'Gradient Boosting',
      predict: fitGradientBoosting(XTrain, yTrain, 40, 0.16, seed + 29),
    },
  ];

  const evaluations: ModelEvaluation[] = [];

  for (const m of models) {
    const calScores = XCal.map((row) => m.predict(row));
    const testScores = XTest.map((row) => m.predict(row));

    const plattFn = fitPlattScaling(calScores, yCal);
    const isoFn = fitIsotonicRegression(calScores, yCal);

    evaluations.push(
      evaluateModel(m.name, 'Uncalibrated', yTest, testScores),
      evaluateModel(
        m.name,
        'Platt Scaling',
        yTest,
        testScores.map(plattFn)
      ),
      evaluateModel(
        m.name,
        'Isotonic Regression',
        yTest,
        testScores.map(isoFn)
      )
    );
  }

  const baseRate = yTest.reduce((a, b) => a + b, 0) / yTest.length;

  return {
    nTrain,
    nCal,
    nTest,
    baseRate,
    yTest,
    evaluations,
  };
}

export function computeThresholdImpact(
  experiment: ExperimentResult,
  threshold: number
): ThresholdStats[] {
  return experiment.evaluations.map((ev) => {
    let count = 0;
    let sumP = 0;
    let sumY = 0;
    for (let i = 0; i < ev.probabilities.length; i++) {
      if (ev.probabilities[i] >= threshold) {
        count++;
        sumP += ev.probabilities[i];
        sumY += experiment.yTest[i];
      }
    }
    const meanPredicted = count > 0 ? sumP / count : null;
    const empiricalRate = count > 0 ? sumY / count : null;
    const gap =
      meanPredicted !== null && empiricalRate !== null
        ? Math.abs(empiricalRate - meanPredicted)
        : null;

    return {
      model: ev.model,
      method: ev.method,
      flaggedCount: count,
      meanPredicted,
      empiricalRate,
      gap,
    };
  });
}
