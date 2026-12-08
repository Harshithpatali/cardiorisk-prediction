const MODEL_KEY = "cardiorisk-ai/models/framingham_model.json";
const BRFSS_MODEL_KEY = "cardiorisk-ai/models/brfss_2022/brfss_2022_model.json";
const ALLOWED_ORIGIN = "*";

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "access-control-allow-origin": ALLOWED_ORIGIN,
      "access-control-allow-methods": "GET,POST,OPTIONS",
      "access-control-allow-headers": "content-type",
      "cache-control": "no-store"
    }
  });
}

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function validateInput(input, model) {
  if (!input || typeof input !== "object" || Array.isArray(input)) throw new Error("Input must be a JSON object.");
  const required = ["age"];
  const indicatorNames = (model.imputer?.indicator_features || [])
    .map(index => model.feature_names[index])
    .filter(Boolean);
  const missingIndicatorNames = indicatorNames.filter(name =>
    input[name] === null || input[name] === undefined || input[name] === ""
  );
  if (missingIndicatorNames.length) {
    throw new Error(
      "Please provide values for " + missingIndicatorNames.join(", ") +
      ". This model uses missing-value indicators for these fields, so blank inputs can distort the estimate."
    );
  }
  for (const name of required) {
    if (input[name] === null || input[name] === undefined || input[name] === "") {
      throw new Error(`A value is required for ${name}.`);
    }
  }
  const ranges = {
    male:[0,1], age:[18,100], education:[1,4], currentSmoker:[0,1],
    cigsPerDay:[0,100], BPMeds:[0,1], prevalentStroke:[0,1],
    prevalentHyp:[0,1], diabetes:[0,1], totChol:[80,700],
    sysBP:[50,300], diaBP:[30,200], BMI:[10,80], heartRate:[30,220], glucose:[30,500]
  };
  for (const name of model.feature_names) {
    const value = input[name];
    if (value === null || value === undefined || value === "") continue;
    const number = Number(value);
    if (!Number.isFinite(number)) throw new Error(`Invalid numeric value for ${name}.`);
    if (ranges[name] && (number < ranges[name][0] || number > ranges[name][1])) {
      throw new Error(`${name} is outside the accepted input range.`);
    }
    if (["male","currentSmoker","BPMeds","prevalentStroke","prevalentHyp","diabetes"].includes(name) && ![0,1].includes(number)) {
      throw new Error(`${name} must be 0 or 1.`);
    }
  }
}

function prepareFeatures(input, model) {
  validateInput(input, model);
  const values = [];
  const raw = [];
  for (let i = 0; i < model.feature_names.length; i++) {
    const name = model.feature_names[i];
    const value = input[name];
    const missing = value === null || value === undefined || value === "";
    const numeric = missing ? model.imputer.statistics[i] : Number(value);
    if (!Number.isFinite(numeric)) throw new Error(`Invalid numeric value for ${name}`);
    raw.push(numeric);
    values.push(numeric);
  }
  for (const index of model.imputer.indicator_features || []) {
    const name = model.feature_names[index];
    const value = input[name];
    values.push(value === null || value === undefined || value === "" ? 1 : 0);
  }
  if (model.scaler) {
    return values.map((v, i) => (v - model.scaler.mean[i]) / model.scaler.scale[i]);
  }
  return values;
}

function predictProbability(features, model) {
  if (model.kind === "logistic_regression") {
    let score = model.intercept[0];
    for (let i = 0; i < features.length; i++) score += features[i] * model.coefficients[0][i];
    return sigmoid(score);
  }
  if (model.kind === "random_forest") {
    let sum = 0;
    for (const tree of model.trees) {
      let node = 0;
      while (tree.children_left[node] !== -1) {
        const feature = tree.feature[node];
        node = features[feature] <= tree.threshold[node]
          ? tree.children_left[node] : tree.children_right[node];
      }
      sum += tree.positive_probability[node];
    }
    return sum / model.trees.length;
  }
  throw new Error("Unsupported exported model type.");
}

async function loadModel(env) {
  const object = await env.MODEL_BUCKET.get(MODEL_KEY);
  if (!object) return null;
  return object.json();
}

async function loadClassificationModel(env) {
  const object = await env.MODEL_BUCKET.get(BRFSS_MODEL_KEY);
  if (!object) return null;
  return object.json();
}

function predictBfrssProbability(input, model) {
  const values = [];
  for (const name of model.numeric_features || []) {
    const raw = input[name];
    const value = raw === null || raw === undefined || raw === ""
      ? model.numeric_imputer[name] : Number(raw);
    if (!Number.isFinite(value)) throw new Error("Invalid numeric value for " + name);
    const mean = model.numeric_scaler?.mean?.[name] ?? 0;
    const scale = model.numeric_scaler?.scale?.[name] ?? 1;
    values.push((value - mean) / (scale || 1));
  }
  for (const name of model.categorical_features || []) {
    const raw = input[name];
    const value = raw === null || raw === undefined || raw === ""
      ? model.categorical_imputer[name] : String(raw);
    const categories = model.categories[name] || [];
    for (const category of categories) values.push(value === category ? 1 : 0);
  }
  let score = 0;
  if (model.kind === "brfss_logistic_regression") {
    if (values.length !== model.coefficients.length) throw new Error("BRFSS model feature schema mismatch.");
    score = model.intercept[0];
    for (let i = 0; i < values.length; i++) score += values[i] * model.coefficients[i];
    return sigmoid(score);
  }
  if (model.kind === "brfss_lightgbm") {
    for (const root of model.trees || []) {
      let node = root;
      while (node.leaf_value === undefined) {
        const feature = Number(node.split_feature);
        const value = values[feature];
        const threshold = Number(node.threshold);
        const decision = node.decision_type || "<=";
        const goLeft = decision === "<=" ? value <= threshold : value === threshold;
        node = goLeft ? node.left_child : node.right_child;
      }
      score += Number(node.leaf_value);
    }
    const slope = Number(model.calibration?.slope ?? 1);
    const intercept = Number(model.calibration?.intercept ?? 0);
    return sigmoid(slope * score + intercept);
  }
  throw new Error("Unsupported BRFSS 2022 model type.");
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "OPTIONS") return new Response(null, {status:204, headers:{
      "access-control-allow-origin": ALLOWED_ORIGIN,
      "access-control-allow-methods": "GET,POST,OPTIONS",
      "access-control-allow-headers": "content-type"
    }});

    if (url.pathname === "/api/health") {
      return json({status:"ok", service:"cardiorisk-api", model_storage:"r2"});
    }
    if (url.pathname === "/api/model") {
      try {
        const model = await loadModel(env);
        if (!model) return json({available:false, message:"Tuned model artifact has not been published yet."},503);
        return json({
          available:true,
          model_name:model.model_name,
          target:model.target,
          feature_names:model.feature_names,
          validation:model.validation,
          disclaimer:model.disclaimer
        });
      } catch {
        return json({available:false,message:"Model metadata could not be loaded."},503);
      }
    }
    if (url.pathname === "/api/classification/model") {
      try {
        const model = await loadClassificationModel(env);
        if (!model) return json({available:false,message:"BRFSS 2022 classification model has not been published."},503);
        return json({available:true,model_name:model.model_name,target:model.target,feature_schema:model.feature_schema||[],validation:model.validation,disclaimer:model.disclaimer});
      } catch {
        return json({available:false,message:"BRFSS 2022 model metadata could not be loaded."},503);
      }
    }
    if (url.pathname === "/api/classification/predict" && request.method === "POST") {
      let input;
      try { input = await request.json(); }
      catch { return json({error:"Request body must be valid JSON."},400); }
      try {
        const model = await loadClassificationModel(env);
        if (!model) return json({error:"BRFSS 2022 classification model is not published yet."},503);
        const probability = predictBfrssProbability(input, model);
        if (!Number.isFinite(probability) || probability < 0 || probability > 1) return json({error:"Model returned an invalid probability."},500);
        return json({target:"HadHeartAttack",predicted_probability:Number(probability.toFixed(6)),probability_percent:Number((probability*100).toFixed(2)),threshold:model.threshold??0.5,predicted_class:probability >= (model.threshold??0.5)?1:0,model_name:model.model_name,validation:model.validation,disclaimer:model.disclaimer});
      } catch (error) { return json({error:error.message||"Classification failed."},400); }
    }
    if (url.pathname === "/api/predict" && request.method === "POST") {
      let input;
      try { input = await request.json(); }
      catch { return json({error:"Request body must be valid JSON."},400); }
      try {
        const model = await loadModel(env);
        if (!model) return json({error:"The tuned model is not deployed yet."},503);
        const features = prepareFeatures(input, model);
        const probability = predictProbability(features, model);
        if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
          return json({error:"Model returned an invalid probability."},500);
        }
        return json({
          target:model.target,
          predicted_probability:Number(probability.toFixed(6)),
          probability_percent:Number((probability*100).toFixed(2)),
          threshold:model.threshold,
          predicted_class:probability >= model.threshold ? 1 : 0,
          model_name:model.model_name,
          validation:model.validation,
          disclaimer:model.disclaimer
        });
      } catch (error) {
        return json({error:error.message || "Prediction failed."},400);
      }
    }
    if (url.pathname.startsWith("/api/")) return json({error:"Not found"},404);
    return env.ASSETS.fetch(request);
  }
};
