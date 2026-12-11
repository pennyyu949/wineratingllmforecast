# Methodology
## 3. LLM-Based Prediction Framework

### 3.0 Theoretical Foundation: Why LLMs Can Predict

Large Language Models (LLMs) are fundamentally **probabilistic sequence models** trained on vast corpora of text data. Their ability to predict wine ratings from climate data stems from several key theoretical principles:

#### 3.0.1 Probabilistic Prediction Mechanism

At its core, an LLM models the conditional probability distribution over possible outputs given an input sequence. For our prediction task, this can be expressed as:

\[
P(\hat{r}_{v,t} | \mathcal{P}_{v,t}, \mathcal{H}_v, \mathcal{E}_v) = \prod_{i=1}^{|\hat{r}_{v,t}|} P(r_i | r_{<i}, \mathcal{P}_{v,t}, \mathcal{H}_v, \mathcal{E}_v)
\]

where:
- \(P(\hat{r}_{v,t} | \cdot)\) is the probability distribution over possible ratings
- \(r_i\) represents the \(i\)-th token/component of the predicted rating
- \(r_{<i}\) denotes all previous tokens/components
- The LLM generates the most likely rating sequence given the context

The predicted rating is obtained by:

\[
\hat{r}_{v,t} = \arg\max_{r \in \mathcal{R}} P(r | \mathcal{P}_{v,t}, \mathcal{H}_v, \mathcal{E}_v)
\]

where \(\mathcal{R} = [0, 5]\) is the valid rating range.

#### 3.0.2 In-Context Learning and Pattern Recognition

LLMs exhibit **in-context learning** capabilities, where they can infer patterns from examples provided in the prompt without explicit parameter updates. This is formalized as:

\[
f_{\text{LLM}}: (\mathcal{E}_v, \mathbf{C}_{v,t}) \mapsto \hat{r}_{v,t}
\]

where the function \(f_{\text{LLM}}\) is implicitly learned during pre-training and activated through the prompt structure. The few-shot examples \(\mathcal{E}_v\) serve as a **non-parametric memory** that guides the model's predictions.

The learning mechanism can be understood through **Bayesian inference**:

\[
P(\hat{r}_{v,t} | \mathbf{C}_{v,t}, \mathcal{E}_v) \propto P(\mathbf{C}_{v,t} | \hat{r}_{v,t}, \mathcal{E}_v) \cdot P(\hat{r}_{v,t} | \mathcal{E}_v)
\]

where:
- \(P(\hat{r}_{v,t} | \mathcal{E}_v)\) is the prior distribution learned from examples
- \(P(\mathbf{C}_{v,t} | \hat{r}_{v,t}, \mathcal{E}_v)\) models the likelihood of climate conditions given a rating

#### 3.0.4 Attention Mechanism and Feature Relationships

The Transformer architecture underlying modern LLMs uses **self-attention** to model relationships between input tokens. The core mechanism enables the model to attend to different parts of the input sequence when generating each output token.

##### 3.0.4.1 Self-Attention Mechanism

For an input sequence of embeddings \(\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_n]\), self-attention computes:

\[
\text{SelfAttention}(\mathbf{X}) = \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

where:
- \(Q = \mathbf{X}W_Q\), \(K = \mathbf{X}W_K\), \(V = \mathbf{X}W_V\) are query, key, and value matrices
- \(W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}} \times d_k}\) are learned projection matrices
- \(d_k\) is the dimension of the key vectors (typically \(d_k = d_{\text{model}} / h\) for \(h\) heads)
- The scaling factor \(\sqrt{d_k}\) prevents the dot products from growing too large

The attention weights are computed as:

\[
\alpha_{ij} = \frac{\exp(Q_i K_j^T / \sqrt{d_k})}{\sum_{k=1}^{n} \exp(Q_i K_k^T / \sqrt{d_k})}
\]

where \(\alpha_{ij}\) represents the attention weight from position \(i\) to position \(j\), indicating how much the model focuses on token \(j\) when processing token \(i\).

##### 3.0.4.2 Multi-Head Attention

Multi-head attention allows the model to attend to information from different representation subspaces:

\[
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W_O
\]

where each head is:

\[
\text{head}_i = \text{Attention}(QW_{Q,i}, KW_{K,i}, VW_{V,i})
\]

and \(W_O\) is the output projection matrix. This enables the model to:
- Capture different types of relationships simultaneously
- Model complex interactions between climate variables
- Learn both local and global dependencies

##### 3.0.4.3 Application to Climate-Rating Prediction

In our prediction context, self-attention enables the model to:

1. **Relate climate variables**: Learn correlations between temperature, precipitation, wind speed, solar radiation, and humidity:
   \[
   \alpha_{\text{temp},\text{precip}} = \text{softmax}\left(\frac{Q_{\text{temp}} K_{\text{precip}}^T}{\sqrt{d_k}}\right)
   \]

2. **Temporal dependencies**: Connect historical patterns to future predictions:
   \[
   \alpha_{t,\text{hist}} = \text{softmax}\left(\frac{Q_t K_{\text{hist}}^T}{\sqrt{d_k}}\right)
   \]
   where \(Q_t\) represents the query for target year \(t\) and \(K_{\text{hist}}\) represents keys from historical years.

3. **Cross-variable interactions**: Understand how multiple factors combine to affect ratings:
   \[
   \hat{r}_{v,t} = \sum_{i,j} \alpha_{ij} \cdot V_j \cdot w_{ij}
   \]
   where \(w_{ij}\) are learned weights for the interaction between variables \(i\) and \(j\).

4. **Contextual encoding**: Each climate variable's representation depends on all other variables:
   \[
   \mathbf{h}_i = \sum_{j=1}^{n} \alpha_{ij} V_j
   \]
   where \(\mathbf{h}_i\) is the contextualized representation of variable \(i\).

The attention weights \(\alpha_{ij}\) provide interpretability by revealing which climate variables and historical patterns the model considers most important for each prediction.

##### 3.0.4.4 Position Encoding and Temporal Modeling

To capture temporal relationships in climate sequences, positional encodings are added to input embeddings:

\[
\text{PE}_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\]

\[
\text{PE}_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\]

where \(pos\) is the position in the sequence and \(i\) is the dimension index. This enables the model to:
- Distinguish between historical years and target years
- Model temporal trends and seasonal patterns
- Understand chronological relationships in climate data

The final input representation combines embeddings and positional encodings:

\[
\mathbf{X} = \mathbf{E} + \mathbf{PE}
\]

where \(\mathbf{E}\) are the token embeddings and \(\mathbf{PE}\) are the positional encodings.

##### 3.0.4.5 Transformer Block Architecture

Each transformer layer consists of:

1. **Multi-head self-attention**:
   \[
   \mathbf{H}_1 = \text{LayerNorm}(\mathbf{X} + \text{MultiHead}(\mathbf{X}))
   \]

2. **Feed-forward network**:
   \[
   \mathbf{H}_2 = \text{LayerNorm}(\mathbf{H}_1 + \text{FFN}(\mathbf{H}_1))
   \]

where the feed-forward network is:

\[
\text{FFN}(\mathbf{x}) = \max(0, \mathbf{x}W_1 + b_1)W_2 + b_2
\]

The residual connections and layer normalization enable:
- **Gradient flow**: Easier training of deep networks
- **Stable representations**: Normalized activations prevent vanishing/exploding gradients
- **Feature refinement**: Progressive refinement of climate-rating relationships through layers

##### 3.0.4.6 Cross-Attention for Context Integration

When processing target year predictions, the model uses cross-attention to integrate historical context:

\[
\text{CrossAttention}(Q_{\text{target}}, K_{\text{hist}}, V_{\text{hist}}) = \text{softmax}\left(\frac{Q_{\text{target}} K_{\text{hist}}^T}{\sqrt{d_k}}\right)V_{\text{hist}}
\]

where:
- \(Q_{\text{target}}\) queries from target year climate data
- \(K_{\text{hist}}, V_{\text{hist}}\) keys and values from historical data

This allows the model to:
- **Retrieve relevant historical patterns**: Find similar climate conditions from the past
- **Weight historical evidence**: Determine which historical years are most relevant for each prediction
- **Combine temporal information**: Integrate both historical context and future projections

The final prediction incorporates both self-attention (within target year) and cross-attention (to history):

\[
\hat{r}_{v,t} = f\left(\text{SelfAttention}(\mathbf{C}_{v,t}), \text{CrossAttention}(\mathbf{C}_{v,t}, \mathbf{H}_v)\right)
\]

#### 3.0.5 Conditional Generation and Structured Output

LLMs generate structured outputs (JSON predictions) through **conditional generation**:

\[
P(\text{JSON} | \mathcal{P}_{v,t}) = P(\text{structure} | \mathcal{P}_{v,t}) \cdot \prod_{k} P(\text{value}_k | \text{structure}, \mathcal{P}_{v,t})
\]

where the model first infers the required structure (predictions array, key factors, etc.) and then fills in specific values (ratings, confidence scores) conditioned on both the structure and the input context.

This enables the model to:
- Generate **multi-year predictions** simultaneously
- Provide **explanatory components** (reasoning, key factors)
- Maintain **consistency** across related predictions

### 3.1 Prediction Model Formulation

The prediction task can be formally expressed as:

\[
\hat{r}_{v,t} = \text{LLM}(\mathcal{P}_{v,t}, \mathcal{H}_v, \mathcal{E}_v)
\]

where:
- \(\hat{r}_{v,t}\) is the predicted rating for variety \(v\) in target year \(t\)
- \(\mathcal{P}_{v,t}\) is the prompt containing climate projections for year \(t\)
- \(\mathcal{H}_v = \{(\bar{r}_{v,y}, \bar{\mathbf{C}}_{v,y}) : y \in Y_{\text{hist}}\}\) is the historical context (ratings and climate) for variety \(v\)
- \(\mathcal{E}_v\) are few-shot examples (if enabled) for variety \(v\)
- \(Y_{\text{hist}}\) is the set of historical years

The prompt \(\mathcal{P}_{v,t}\) is constructed as:

\[
\mathcal{P}_{v,t} = \mathcal{T} \cup \mathcal{H}_v \cup \mathcal{C}_{v,t} \cup \mathcal{E}_v
\]

where:
- \(\mathcal{T}\) is the task template and instructions
- \(\mathcal{C}_{v,t} = \{\bar{C}_{v,t,m} : m \in \{1, \ldots, 12\}\}\) is the monthly climate data for target year \(t\)
- \(\mathcal{E}_v\) is the few-shot example set (if prompt technique is 'few-shot')

### 3.2 Prompt Engineering Strategies

Two distinct prompt engineering techniques are implemented:

#### 3.2.1 Few-Shot Prompting

The few-shot approach provides the LLM with **exemplar cases** from historical data:

- **Selection criterion**: The earliest 5 years with available rating data for each grape variety
  \[
  \mathcal{E}_v = \{(y_i, \bar{r}_{v,y_i}, \bar{\mathbf{C}}_{v,y_i}) : y_i \in Y_{\text{earliest}}^v, |Y_{\text{earliest}}^v| = 5\}
  \]
  where \(Y_{\text{earliest}}^v\) are the 5 earliest years with available ratings for variety \(v\)

- **Example structure**: Each example includes:
  - Year \(y_i\)
  - Actual historical rating \(\bar{r}_{v,y_i}\)
  - Complete climate data \(\bar{\mathbf{C}}_{v,y_i}\) for that year
  - Contextual information about growing conditions

This approach leverages the LLM's in-context learning capabilities to infer patterns from historical examples. The prediction function becomes:

\[
\hat{r}_{v,t} = \text{LLM}(\mathcal{P}_{v,t} | \mathcal{E}_v)
\]

where the LLM learns the mapping \(f: (\mathbf{C}_{v,t}, \mathcal{E}_v) \mapsto \hat{r}_{v,t}\) from the provided examples.

**Example Few-Shot Prompt Structure:**

```
## Few-Shot Examples

*These are examples from the earliest years in the dataset showing the relationship 
between climate conditions and actual wine ratings. Use these as reference when making predictions.*

### Example: Year 2018

**Actual Rating:** `3.85`

**Climate Data:**
```
Year: 2018
Growing Season: April - October (Northern Hemisphere)
Average Temperature: 15.2°C
Growing Season Total Precipitation: 450.3 mm
Monthly Precipitation:
  April: 45.2 mm
  May: 52.1 mm
  ...
Average Wind Speed: 3.2 m/s
Average Solar Radiation: 185.5 W/m²
Average Humidity: 68.5%
```

### Example: Year 2019

**Actual Rating:** `4.12`

**Climate Data:**
[...]
```

The LLM uses these examples to understand the relationship between specific climate patterns and resulting wine quality ratings, enabling pattern-based predictions for future years.

#### 3.2.2 Meta-Prompting

The meta-prompting technique employs a **meta-cognitive framework** that guides the LLM through a structured reasoning process:

1. **Task Understanding**: Analysis of key factors influencing wine ratings
   - Identify factor set: \(\mathcal{F}_v = \{f_1, f_2, \ldots, f_k\}\) for variety \(v\)
   - Each factor \(f_i\) represents a climate variable or combination thereof

2. **Strategy Development**: Formulation of prediction strategy and factor weighting
   - Define factor weights: \(\mathbf{w} = \{w_1, w_2, \ldots, w_k\}\) where \(\sum_{i=1}^{k} w_i = 1\)
   - Establish evaluation function: \(g(\mathbf{C}_{v,t}, \mathbf{w}) \mapsto s_{v,t}\)

3. **Pattern Recognition**: Identification of patterns from historical data
   - Historical statistics:
     \[
     \mu_{r,v} = \frac{1}{|Y_{\text{hist}}|} \sum_{y \in Y_{\text{hist}}} \bar{r}_{v,y}
     \]
     \[
     \sigma_{r,v} = \sqrt{\frac{1}{|Y_{\text{hist}}|-1} \sum_{y \in Y_{\text{hist}}} (\bar{r}_{v,y} - \mu_{r,v})^2}
     \]
   - Range: \([\min_{y \in Y_{\text{hist}}} \bar{r}_{v,y}, \max_{y \in Y_{\text{hist}}} \bar{r}_{v,y}]\)

4. **Prediction Framework**: Establishment of evaluation criteria and thresholds
   - Define mapping: \(\hat{r}_{v,t} = h(s_{v,t}, \mu_{r,v}, \sigma_{r,v}, \mathbf{C}_{v,t})\)
   - Set thresholds: \(\tau_{\text{optimal}}, \tau_{\text{moderate}}, \tau_{\text{poor}}\) for suitability classification

5. **Validation Check**: Consistency verification before final predictions
   - Check: \(|\hat{r}_{v,t} - \mu_{r,v}| \leq 3\sigma_{r,v}\) (outlier detection)
   - Verify: \(s_{v,t} \in [0, 1]\) and \(\hat{r}_{v,t} \in [0, 5]\)

This approach encourages explicit reasoning and strategy formulation before prediction generation. The prediction function becomes:

\[
\hat{r}_{v,t} = \text{LLM}(\mathcal{P}_{v,t}^{\text{meta}} | \mathcal{M})
\]

where \(\mathcal{M}\) is the meta-cognitive framework and \(\mathcal{P}_{v,t}^{\text{meta}}\) includes structured reasoning steps.

**Example Meta-Prompt Structure:**

```
## Meta-Cognitive Analysis Framework

Before making predictions, please follow this structured thinking process:

### Step 1: Task Understanding
Analyze the prediction task for **Pinot Noir** in **Burgundy**:
- What are the key factors that historically influence wine ratings for this variety?
- How do climate conditions in Burgundy specifically affect this grape variety?
- What patterns do you observe in the historical rating data?

### Step 2: Strategy Development
Develop your prediction strategy:
- What climate indicators are most critical for each target year (2030, 2040, 2050, 2060, 2070, 2080)?
- How will you weight different climate factors (temperature, precipitation, etc.)?
- What thresholds or patterns will you use to assess quality?

### Step 3: Pattern Recognition
Identify patterns from historical data:
- Historical average rating: 3.85 ± 0.32
- Rating range: 3.20 to 4.50
- Consider: What years had exceptional ratings? What climate conditions contributed?

### Step 4: Prediction Framework
Establish your prediction framework:
- How will you evaluate climate suitability (0.0-1.0 scale) for each year?
- What combination of factors will determine the final rating (0.0-5.0)?
- How will you handle extreme climate conditions or anomalies?

### Step 5: Validation Check
Before finalizing predictions:
- Are your predictions consistent with historical patterns?
- Do the ratings reflect the climate conditions appropriately?
- Are growth_suitability scores aligned with predicted ratings?

**Please start by sharing your analysis from Steps 1-3, then we'll proceed to predictions.**
```

This structured approach requires the LLM to explicitly articulate its reasoning process, leading to more transparent and potentially more reliable predictions.


### 3.4 Response Validation and Error Handling

The system implements **robust validation mechanisms**:

1. **JSON Extraction**: Multiple fallback strategies for extracting JSON from LLM responses:
   - Code block detection (```json)
   - Regex-based pattern matching
   - Brace-counting algorithms

2. **Field Validation**: 
   - Rating range validation (0.0-5.0)
   - Growth suitability validation (0.0-1.0)
   - Required field presence checks
   - Data type verification

3. **Retry Logic**:
   - Maximum 5 conversation turns
   - Maximum 3 retries for final prediction validation
   - Explicit error messages sent back to LLM for correction
t
4. **Connection Error Handling**:
   - Retry mechanisms for network failures
   - Timeout management
   - Graceful degradation

## 4. Prediction Output Structure

Each prediction includes:

### 4.1 Core Predictions

For each target year \(t\) and grape variety \(v\), the LLM generates:

- **Predicted Rating**: \(\hat{r}_{v,t} \in [0, 5]\)

- **Growth Suitability**: \(s_{v,t} \in [0, 1]\), where:
  - \(s_{v,t} = 1.0\): Optimal climate conditions
  - \(s_{v,t} = 0.5\): Moderate/acceptable conditions
  - \(s_{v,t} = 0.0\): Poor/unsuitable conditions

- **Confidence**: \(c_{v,t} \in [0, 1]\), representing the model's confidence in the prediction

The relationship between predicted rating and growth suitability can be expressed as:

\[
\hat{r}_{v,t} = f(s_{v,t}, \mathbf{C}_{v,t}, \mathbf{H}_v, \theta)
\]

where:
- \(\mathbf{C}_{v,t}\) is the climate vector for variety \(v\) in year \(t\)
- \(\mathbf{H}_v\) is the historical context for variety \(v\)
- \(\theta\) represents the LLM's learned parameters from training data

### 4.2 Explanatory Components
- **reasoning**: Year-specific explanation for the prediction
- **key_factors**: Top 3-5 factors affecting the specific year's rating
  - Factor name
  - Impact direction (positive/negative/neutral)
  - Detailed description
- **overall_key_factors**: 5-7 factors affecting ratings across all years
  - Factor name
  - Importance level (high/medium/low)
  - General description
### 5.3 Cross-Region Validation

The system supports validation across multiple wine regions:
- Each region is processed independently
- Region-specific target years can be configured
- Validation metrics are calculated per-region and aggregated

## 5. Prediction Workflow

### 5.1 Overall Process Flow

The complete prediction workflow follows a structured pipeline from data loading to final validation:

```mermaid
flowchart TD
    Start([Start: Region R, Variety v, SSP Scenario s]) --> LoadData[Load SSP Climate Data<br/>and Historical Ratings]
    
    LoadData --> ExtractHist[Extract Historical Context<br/>H_v = ratings + climate<br/>Calculate: μ_r, σ_r, range]
    
    ExtractHist --> ExtractTarget[Extract Target Climate<br/>C_v,t for t ∈ Y_target]
    
    ExtractTarget --> SelectPrompt{Select Prompt<br/>Technique}
    
    SelectPrompt -->|Few-Shot| BuildFewShot[Build Few-Shot Prompt<br/>P_v,t = T ∪ H_v ∪ C_v,t ∪ E_v<br/>Include 5 earliest examples]
    
    SelectPrompt -->|Meta-Prompt| BuildMeta[Build Meta-Prompt<br/>P_v,t^meta = T^meta ∪ H_v ∪ C_v,t ∪ M<br/>Include reasoning framework]
    
    BuildFewShot --> InitLLM[Initialize LLM Conversation<br/>Send Initial Prompt]
    BuildMeta --> InitLLM
    
    InitLLM --> LLMResponse[LLM Generates Response<br/>Using Attention Mechanism]
    
    LLMResponse --> ExtractJSON[Extract JSON from Response<br/>Parse predictions structure]
    
    ExtractJSON --> ValidateFields{Validate Fields<br/>r_v,t ∈ [0,5]?<br/>s_v,t ∈ [0,1]?<br/>All required fields?}
    
    ValidateFields -->|Invalid| ErrorHandling[Send Error Message<br/>to LLM for Correction]
    
    ErrorHandling --> CheckTurns{Check Turn Count<br/>T < 5?}
    
    CheckTurns -->|Yes| InitLLM
    CheckTurns -->|No| ValidationFailed([Validation Failed])
    
    ValidateFields -->|Valid| CheckComplete{All Years<br/>Predicted?}
    
    CheckComplete -->|No| RequestMissing[Request Missing Years]
    RequestMissing --> CheckTurns
    
    CheckComplete -->|Yes| StoreResults[Store Predictions<br/>with Metadata]
    
    StoreResults --> CalcMetrics[Calculate Validation Metrics<br/>For Historical Years:<br/>MSE, RMSE, MAE]
    
    CalcMetrics --> End([End: Predictions Saved])
    
    ValidationFailed --> End
    
    style Start fill:#e1f5ff
    style End fill:#e1f5ff
    style ValidationFailed fill:#ffcccc
    style LoadData fill:#fff4e1
    style ExtractHist fill:#fff4e1
    style ExtractTarget fill:#fff4e1
    style BuildFewShot fill:#e8f5e9
    style BuildMeta fill:#e8f5e9
    style LLMResponse fill:#f3e5f5
    style ValidateFields fill:#fff9c4
    style StoreResults fill:#e1f5ff
    style CalcMetrics fill:#e1f5ff
```

### 5.2 Prompt Construction Flow

The prompt construction process adapts based on available tokens and prompt technique:

```mermaid
flowchart LR
    Start([Start Prompt Construction]) --> EstimateTokens[Estimate Fixed Content Tokens<br/>Base prompt + Instructions + Meta-prompt]
    
    EstimateTokens --> CheckSpace{Available Tokens<br/>Sufficient?}
    
    CheckSpace -->|No| Simplify[Apply Simplification:<br/>- Reduce historical years<br/>- Use compact climate format<br/>- Simplify instructions]
    
    Simplify --> CheckSpace
    
    CheckSpace -->|Yes| BuildBase[Build Base Prompt<br/>Variety + Region + Years + SSP]
    
    BuildBase --> AddRatings[Add Historical Ratings Table<br/>Year | Mean | Std Dev | Min | Max | Count]
    
    AddRatings --> CheckTechnique{Prompt Technique?}
    
    CheckTechnique -->|Few-Shot| AddExamples[Add Few-Shot Examples<br/>E_v: 5 earliest years<br/>with ratings + climate]
    
    CheckTechnique -->|Meta-Prompt| AddMeta[Add Meta-Prompt Framework<br/>M: 5-step reasoning process]
    
    AddExamples --> AddHistClimate[Add Historical Climate<br/>Selected years with<br/>smart selection algorithm]
    
    AddMeta --> AddHistClimate
    
    AddHistClimate --> AddTargetClimate[Add Target Years Climate<br/>C_v,t for all t ∈ Y_target]
    
    AddTargetClimate --> AddReference[Add Reference Ratings<br/>if available for validation]
    
    AddReference --> AddInstructions[Add Instructions<br/>JSON format + Requirements]
    
    AddInstructions --> FinalCheck{Token Limit<br/>Exceeded?}
    
    FinalCheck -->|Yes| IterativeReduce[Iterative Reduction:<br/>- Reduce target years<br/>- Truncate climate data<br/>- Simplify format]
    
    IterativeReduce --> FinalCheck
    
    FinalCheck -->|No| End([Final Prompt Ready])
    
    style Start fill:#e1f5ff
    style End fill:#e1f5ff
    style CheckSpace fill:#fff9c4
    style Simplify fill:#ffcccc
    style CheckTechnique fill:#fff9c4
    style FinalCheck fill:#fff9c4
    style IterativeReduce fill:#ffcccc
```

### 5.3 LLM Interaction Flow

The multi-turn conversation process ensures robust prediction generation:

```mermaid
sequenceDiagram
    participant System
    participant LLM
    participant Validator
    
    System->>LLM: Send Initial Prompt P_v,t<br/>(with context + examples)
    
    LLM->>System: Generate Response R_1<br/>(using Self-Attention + Cross-Attention)
    
    System->>Validator: Extract JSON from R_1
    
    alt JSON Valid and Complete
        Validator->>System: Validation Success
        System->>System: Store Predictions
    else JSON Invalid or Incomplete
        Validator->>System: Validation Error Details
        System->>LLM: Send Error Message<br/>Request Correction
        
        LLM->>System: Generate Corrected Response R_2
        
        System->>Validator: Re-validate JSON
        
        alt Still Invalid (Turn < 5)
            loop Up to 5 Turns
                System->>LLM: Refine Request
                LLM->>System: Updated Response
                System->>Validator: Validate
            end
        else Max Turns Reached
            System->>System: Log Failure
        end
    end
    
    System->>System: Calculate Metrics<br/>(for historical years)
```

### 5.4 Attention Mechanism Flow

The internal attention computation process within the LLM:

```mermaid
flowchart TD
    Input[Input: Climate Data C_v,t<br/>+ Historical Context H_v] --> Embed[Token Embedding<br/>E = Embed C_v,t]
    
    Embed --> PosEnc[Add Positional Encoding<br/>X = E + PE]
    
    PosEnc --> SelfAttn[Self-Attention Layer<br/>Q, K, V = XW_Q, XW_K, XW_V<br/>Attention = softmax QK^T/√d_k V]
    
    SelfAttn --> MultiHead[Multi-Head Attention<br/>Concat head_1, ..., head_h<br/>Apply W_O]
    
    MultiHead --> CrossAttn[Cross-Attention<br/>Q_target, K_hist, V_hist<br/>Integrate historical patterns]
    
    CrossAttn --> FFN[Feed-Forward Network<br/>FFN x = ReLU xW_1 + b_1 W_2 + b_2]
    
    FFN --> LayerNorm[Layer Normalization<br/>+ Residual Connection]
    
    LayerNorm --> Repeat{More Layers?}
    
    Repeat -->|Yes| SelfAttn
    Repeat -->|No| OutputProj[Output Projection<br/>Generate JSON Structure]
    
    OutputProj --> Generate[Generate Predictions<br/>r_v,t, s_v,t, key_factors]
    
    Generate --> End([Output: JSON Predictions])
    
    style Input fill:#e1f5ff
    style End fill:#e1f5ff
    style SelfAttn fill:#f3e5f5
    style CrossAttn fill:#f3e5f5
    style MultiHead fill:#f3e5f5
```

## 6. Experimental Design

### 6.1 Experimental Factors

1. **SSP Scenarios**: Three climate pathways (SSP1-2.6, SSP2-4.5, SSP5-8.5)
2. **Prompt Techniques**: Few-shot vs. Meta-prompting
3. **Grape Varieties**: Multiple varieties per region
4. **Target Years**: Historical (2018-2019) and future (2030-2080)
5. **Wine Regions**: Multiple regions across Northern and Southern Hemispheres

### 6.2 Experimental Procedure

For each combination of region \(R\), grape variety \(v\), and SSP scenario \(s\):

1. **Data Loading**: Load SSP scenario data and historical ratings
   - Dataset: \(\mathcal{D}_{R,v,s} = \{(y, r, \mathbf{C}) : y \in Y, r \in \mathbb{R}, \mathbf{C} \in \mathbb{R}^{12 \times 5}\}\)

2. **Historical Context Extraction**: Aggregate historical ratings and climate data
   - Historical set: \(\mathcal{H}_{R,v} = \{(\bar{r}_{v,y}, \bar{\mathbf{C}}_{v,y}) : y \in Y_{\text{hist}}\}\)
   - Statistics: \(\mu_{r,v}, \sigma_{r,v}, r_{v}^{\min}, r_{v}^{\max}\)

3. **Target Climate Extraction**: Extract projected climate for target years
   - Target set: \(\mathcal{T}_{R,v,s} = \{\bar{\mathbf{C}}_{v,t} : t \in Y_{\text{target}}\}\)

4. **Prompt Construction**: Build initial prompt with context and examples
   - Few-shot: \(\mathcal{P}_{v,t} = \mathcal{T} \cup \mathcal{H}_{R,v} \cup \{\bar{\mathbf{C}}_{v,t}\} \cup \mathcal{E}_v\)
   - Meta-prompt: \(\mathcal{P}_{v,t}^{\text{meta}} = \mathcal{T}^{\text{meta}} \cup \mathcal{H}_{R,v} \cup \{\bar{\mathbf{C}}_{v,t}\} \cup \mathcal{M}\)

5. **LLM Interaction**: Multi-turn conversation to generate predictions
   - Conversation: \(\mathcal{C} = \{m_1, m_2, \ldots, m_T\}\) where \(T \leq 5\)
   - Each message: \(m_i = (\text{role}_i, \text{content}_i)\)

6. **Response Parsing**: Extract and validate JSON predictions
   - Parse: \(\text{JSON}(\text{response}) \mapsto \{\hat{r}_{v,t}, s_{v,t}, c_{v,t}, \mathbf{K}_{v,t}\}\)
   - Validate: \(\hat{r}_{v,t} \in [0, 5], s_{v,t} \in [0, 1], c_{v,t} \in [0, 1]\)

7. **Result Storage**: Save predictions with metadata
   - Output: \(\{(t, v, \hat{r}_{v,t}, s_{v,t}, c_{v,t}, \mathbf{K}_{v,t}) : t \in Y_{\text{target}}\}\)

8. **Validation**: Calculate metrics for historical years
   - For \(t \in Y_{\text{hist}}\): Compute MSE, RMSE, MAE using \(r_{v,t}\) (true) and \(\hat{r}_{v,t}\) (predicted)

### 6.3 Experimental Design Space

The full experimental design encompasses:

\[
|\mathcal{R}| \times |\mathcal{V}| \times |\mathcal{S}| \times |\mathcal{P}| \times |Y_{\text{target}}|
\]

where:
- \(\mathcal{R}\) is the set of regions
- \(\mathcal{V}\) is the set of grape varieties
- \(\mathcal{S} = \{\text{SSP1-2.6}, \text{SSP2-4.5}, \text{SSP5-8.5}\}\) is the set of SSP scenarios
- \(\mathcal{P} = \{\text{few-shot}, \text{meta-prompt}\}\) is the set of prompt techniques
- \(Y_{\text{target}}\) is the set of target years

The total number of predictions generated is:

\[
N_{\text{total}} = \sum_{R \in \mathcal{R}} \sum_{v \in \mathcal{V}_R} \sum_{s \in \mathcal{S}} \sum_{p \in \mathcal{P}} |Y_{\text{target}}|
\]

where \(\mathcal{V}_R\) is the set of varieties for region \(R\).


## 7. Methodological Innovations

### 7.1 Hybrid Approach
The methodology combines:
- **Data-driven elements**: Historical patterns and climate projections
- **Knowledge-driven elements**: LLM's domain knowledge about wine and climate
- **Interactive refinement**: Multi-turn conversation for clarification

### 7.2 Explainability
Unlike black-box models, this approach provides:
- **Explicit reasoning**: LLM-generated explanations for each prediction
- **Factor identification**: Key factors affecting predictions
- **Confidence scores**: Uncertainty quantification

### 7.3 Flexibility
The framework supports:
- **Multiple LLM backends**: Easy switching between models
- **Configurable prompt techniques**: Few-shot, meta-prompting, or baseline
- **Region-specific customization**: Hemisphere awareness, custom target years

## 9. Reproducibility

The methodology ensures reproducibility through:
- **Deterministic data processing**: Standardized aggregation procedures
- **Configurable parameters**: All settings in `config.py`
- **Comprehensive logging**: Full conversation logs for analysis
- **Version control**: Code and configuration tracked in git
