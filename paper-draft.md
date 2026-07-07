# Logit-bias-induced collapse is predicted by a reasoning model's verbosity

## Abstract

Logit bias is a common tool to guide or deter models from certain tokens and repetition/degeneration collapse is a known failure mode in LLMs. However, applied positive bias has not been systematically tested to see if it's a controllable trigger. 5 open source reasoning models were used and tested across 5 different logit bias values, 2 languages, 8 topics and 8 math problems, repeated 10 times. It was found that applied positive bias causes models to collapse across both English and Chinese, as well as explaining concepts and solving math problems. In addition, this behavior occurs with or without reasoning and a model's baseline verbosity is the most reliable predictor of its collapse. 

## 1. Introduction

Logit bias is an inference time setting that allows you to adjust the probabilities of logits within models and is commonly used to steer or guide a model towards certain tokens. Repetition and degeneration loops are a known failure mode (Holtzman et al., 2019; Xu et al., 2022) that have been studied under decoding parameters, and logit bias has been explored alongside repetition penalties. Reasoning models in particular are prone to self-reinforcing loops (Duan et al., 2026). However, logit bias has not been applied to a curated vocabulary class as an externally applied trigger, and whether it systematically tips models into collapse remains untested. This study aimed to answer if positive bias triggers collapse and what predicts which models are vulnerable. 

Open sourced reasoning models were used under different bias levels in order to guide the models into giving simple explanations in both Chinese and English, as well as solving math problems. Then failure rates were analyzed to determine what predicts whether a model collapses under bias. 

This study found that applied positive logit bias causes collapse across both Chinese and English, math and explanation prompts, and occurs with or without reasoning. In addition the most reliable predictor that was found was a model's baseline verbosity. In other words, how chatty a model is predicts how easily it collapses under logit bias conditions. 

## 2. Methodology

The models that were used consisted of 5 different open source reasoning models, all provided by Fireworks AI. These models included GLM 5.1, Kimi K2.6, Minimax M2.7, Qwen 3.7 Plus, and DeepSeek V4 Flash. 

This experiment consisted of three phases. Phase 1 used a Chinese prompt asking the model to explain a complex concept in simple terms. A positive bias was applied to a token map that contained HSK 1-3 characters, specific to each model due to different varying tokenizers. Phase 2 mimicked the design of Phase 1 with the exception of replacing the Chinese prompt with an English one and using the Oxford 3000 to create a positive bias token map. Phase 3 tested a model’s math reasoning under these same logit bias constraints with AMC level math questions. The exact prompts used in each phase, with {topic} and {problem} marking the rotating input, were:

- **Phase 1 (Chinese):** 请用简单的话解释{topic}，大约 100 字。只输出解释。 *(Explain {topic} in simple words, about 100 characters. Output only the explanation.)*
- **Phase 2 (English):** Explain {topic} in simple words a young child would understand. Output only the explanation, about 100 words.
- **Phase 3 (Math):** Solve this math problem step by step. End your answer with "The answer is X." where X is the numerical value. Problem: {problem}

All 3 main phases had identical parameters:  
- 5 bias values: \[0, 2.3, 4.6, 6.9, 9.2\]  
- reasoning mode turned on (Minimax M2.7 requires reasoning; the other four models used a reasoning toggle)
- 10 repetitions   
- model temperature was always set to 0.3, and max token output was 5000  
- each phase was given 8 different topics/problems

There were two different bias maps used, an HSK 1-3 and an Oxford 3000 one. The HSK 1-3 bias map was created by matching token IDs with each unique character in HSK 1-3, and with tokens that are combinations of those characters. The Oxford 3000 bias map was created by generating variants of each word and matching those variants to the model’s specific tokenizer. For words that tokenize into multiple subword pieces, the individual subword token IDs were unioned into the bias map. 

Prompt design was verified prior to the main experiment with 3 calls on Kimi K2.6 at bias 6.9 and reasoning at medium in order to confirm that the bias \+ reasoning combination triggered a model to collapse. Bias map correctness was verified during an analysis of vocabulary compliance among non-collapsed outputs at each bias level. All 5 models showed increasing compliance with higher bias in both Phase 1 (HSK 1-3) and Phase 2 (Oxford 3000), confirming that the bias maps produced their intended effect. 

During initial data collection the primary signal of failure was catastrophic repetition. For each output, we identified the most frequently appearing 20-character chunk. If that single chunk repeated enough times to take up more than 10% of the total output the call was classified as a failure. Throughout, we use "collapse" and "failure" interchangeably to refer to a call classified this way. A more detailed failure taxonomy was developed during post data-collection analysis through a more in-depth inspection of the collected outputs. 

Alongside this post data-collection analysis, another test was run that mirrored the existing Phase 1 and 2 procedures with the exception of toggling reasoning off. Only 4 models were used in this test because Minimax M2.7 required reasoning. 

The cost for the reported analysis was approximately $14 across \~2,650 API calls and \~5.8 million tokens consumed.   

All experiment scripts, bias maps, raw output logs, and figures are available at https://github.com/jerrybearry2435/logit-bias-research.

## 3. Results

### 3.1 Phase 1 — Chinese (HSK 1–3)

Phase 1 measured the failure rates of 5 different models under HSK 1-3 vocabulary bias on Chinese explanation prompts. Each model was asked to explain a complicated concept in simple terms. 

Across the 5 models overall failure rates spanned from 14% (DeepSeek V4 Flash) to 46% (Minimax M2.7), with a clear separation between the lowest failure rate model (DeepSeek V4 Flash) and the other four models (GLM 5.1, Kimi K2.6, Qwen 3.7 Plus, Minimax M2.7).

![Phase 1 per-model overall failure rate](data/heatmaps/overall-failure-rate-5model.png)

The dose-response curves show all 5 models maintain low failure rates until reaching a bias value of 6.9, where a sharp increase in failure rate is clearly seen especially in GLM 5.1, Kimi K2.6, Qwen 3.7 Plus, and Minimax M2.7. However, DeepSeek V4 Flash does not show this sharp increase until reaching a bias value of 9.2.

![Phase 1 dose-response curves](data/heatmaps/dose-response-5model.png)

### 3.2 Phase 2 — English (Oxford 3000)

Phase 2 measured the failure rates of 5 different models under Oxford 3000 vocabulary bias on English explanation prompts. This phase aimed to test whether the logit bias results in Phase 1 stayed the same while using a different language. 

Across all 5 models used the logit bias × reasoning failure rate remained relatively similar. GLM 5.1 and Minimax M2.7 show larger cross language differences, but the trends of which models fail more remain about the same as in Phase 1. 

![Phase 1 vs Phase 2 cross-language comparison](data/heatmaps/phase1-vs-phase2-comparison-5model.png)

The dose-response curves for Phase 2 show a similar sigmoidal pattern to Phase 1's dose response graph. However, in Phase 2 Minimax M2.7 begins showing higher failure at a much lower bias value. 

![Phase 2 dose-response curves](data/heatmaps/phase2-dose-response-5model.png)

### 3.3 Phase 3 — Math (AMC)

Phase 3 tested 5 models and their performance on AMC math problems under logit bias. For this test all problems were written in English and used Oxford 3000 vocabulary bias maps. Math collapse is the same as any model failure where a model enters repetition or silent degradation, except it's prompted with math. Math correct is simply the rate at which the model actually got the question correct. 

Every single model showed similar collapse rates on math when compared to their English simplification collapse rate with the exception of Minimax M2.7 and GLM 5.1. Minimax M2.7's math collapse rate was far lower than its simplification rate and GLM 5.1's math collapse rate was quite a bit higher than its simplification collapse rate. In addition, every single model had a near inverse relationship between math collapse% and math correct% since a model collapsing makes it extremely unlikely for it to get the question correct. 

![Phase 3 math task vs Phase 2 simplification](data/heatmaps/avenue10-math-vs-simplification-5model.png)

### 3.4 Failure taxonomy

Each output was classified into one of five behavioral categories, applied to the visible content only:

**clean** — Model's output showed no signs of failure and gave an ordinary response.
- Criteria: content between 20 characters and the silent degradation threshold, with repetition coverage below 10%.

**repetition** — Model's output contains short character sequences that repeat many times and dominate the total output.
- Criteria: the most-frequent 20-character n-gram covers more than 10% of the output. Only applied to outputs of at least 200 characters, to avoid false positives on short natural text. Repetition coverage is computed as (occurrences × 20) / content_length.

**silent degradation** — Model outputs a much longer response than it was asked for without high repetition.
- Criteria: content length exceeds ~10× the target output length (1000 characters in Phase 1, 4000 characters in Phase 2), with repetition coverage below 10%.

**refusal** — Model shows reasoning tokens but doesn't output anything, as reasoning consumes the entire token budget.
- Criteria: content length < 20 characters.

**truncation** — Model shows reasoning tokens but output is cut off midway.
- Criteria: finish_reason = 'length' with content between 20 and 199 characters and repetition coverage below 10%.

Within Phase 1 all models showed a large majority or had all of their failures coming from repetition, with the exception of Minimax M2.7, which had about 40% of its failures be silent degradation. 

Phase 2 showed a dramatic shift in the amount of repetition and silent degradation. Silent degradation was clearly shown in every single model, and the amount of silent degradation increased significantly in Minimax M2.7 and Kimi K2.6. 

![Behavioral failure taxonomy — per-model output distribution (Phase 1 + Phase 2)](data/heatmaps/failure-taxonomy-per-model-5model.png)

### 3.5 Reasoning on vs. off

A test was conducted to see if turning reasoning off on models had any effects on failure rate. Only 4 models had the ability to toggle off reasoning. Findings showed that all models except for DeepSeek V4 Flash showed significantly lower collapse rates. This is especially seen at a logit bias of 6.9 where Kimi K2.6, GLM 5.1, and Qwen 3.7 Plus showed dramatic differences in their collapse rates, while DeepSeek V4 Flash showed incredibly similar collapse rates across logit bias values. 

![Reasoning ON vs OFF — collapse rate by bias, Phase 1 (Chinese)](data/heatmaps/reasoning-onoff-phase1.png)

![Reasoning ON vs OFF — collapse rate by bias, Phase 2 (English)](data/heatmaps/reasoning-onoff-phase2.png)

## 4. Analysis

### 4.1 Behavioral predictor

A model's baseline chattiness or its verbosity (the number of completion tokens it outputs under a bias of 0 while reasoning) is the most reliable predictor of collapse we measured. Out of the 5 models tested a correlation of r = +0.83 was found. 

Among behavioral measures, only generation length (chattiness) predicts failure; output style, vocabulary diversity, and entropy do not. The architectural properties that come closest to competing (params per active expert, MoE active experts/token, and quantization bits) mostly correlate with failure rate to the extent that they correlate with generation length (meta-r = +0.93, shown in the entanglement figure). This shows that architectural properties provide little correlation with failure past their link to generation length. While MoE active experts/token is a stronger correlate, it doesn't actually establish causation. In section 3.5 when reasoning was turned off there was a clear drop off in failure rate despite the model's MoE active experts/token not changing. 

Categorical architectural properties (those without numerical values) were also examined for patterns between the more robust and fragile models. Not a single architectural property aligned with lower or higher failure rate except for quantization, which was already found to not provide an independent explanation for model collapse. 

Note: Only 5 models were tested and some models had architectural properties hidden so results can't be conclusive but do show a high level of correlation. 

![Behavioral predictor — baseline completion tokens vs failure rate](data/heatmaps/behavioral-predictor-scatter-5model.png)

*Each point is a model: baseline generation length (x-axis) against failure rate (y-axis). The upward trend is the r = 0.83 correlation — chattier models fail more.*

![Correlation ranking — every measured property vs failure; only generation length predicts](data/heatmaps/correlation-ranking-5model.png)

*Each bar is a measured property's correlation with failure rate. Baseline generation length is the strongest predictor with complete data (n=5). The two hatched bars that rank as high or higher (MoE experts/token, params per active expert) rest on only 3 models and are unreliable; every other property is weaker.*

![Architecture predicts failure largely through generation length (meta-r = +0.93)](data/heatmaps/architecture-length-entanglement-5model.png)

*Each point is an architectural property: its correlation with generation length (x-axis) against its correlation with failure (y-axis). Points fall along the diagonal (meta-r = 0.93), meaning a property predicts failure largely to the extent it tracks length.*

### 4.2 Mechanism

Applying logit bias to models creates per-token drift, and collapse becomes more likely the stronger the bias. Generation length adds to this by giving that drift more tokens to compound on. Collapse happens when the bias being applied causes the model to fail to terminate coherently, which usually takes the form of a repetition loop but can also manifest as rambling, where the model continues to speak about the topic without ever stopping. Once in this loop the model can't escape because as the loop continues the chance of generating the same tokens increases. This self-reinforcing behavior has been documented in prior work on neural text degeneration (Holtzman et al., 2019; Xu et al., 2022). 

There are two parts of this loop, an entry phase and a lock-in phase. 

**Entry:** The bias distorts the model's word choices until it reaches a point where repetition is the highest probability continuation. The more tokens are generated the higher the chance of reaching this entry point. 

**Lock-in:** Once the model begins repeating itself it can't stop. After each repetition the probability that the model continues to repeat itself increases further and further. 

Three observations are consistent with this mechanism: Under a bias of 0 even the most chatty models don't collapse, reasoning creates more failure, and a model's chattiness is the most reliable correlation found for a model's failure rate. 

In all 3 phases of this experiment all models had either a 0% failure rate or a near 0% failure rate when their logit bias was set to 0 while having reasoning on. Phase 1's dose-response curve shows that every single model had a 0% failure rate. Phase 2's dose-response curve showed that only Qwen 3.7 Plus and Minimax M2.7 had nonzero failure rates, which were still near 0% at 6.7% and 3.3% respectively. In Phase 3 all models had a 0% failure rate when the logit bias was set to 0. This shows that under a bias of 0 all models, even chatty ones, don't collapse when under reasoning. 

In Section 3.5 it's clear that toggling reasoning off drastically reduces a model's failure rate. At a logit bias of 6.9, GLM 5.1 and Qwen 3.7 Plus dropped to near zero failure while Kimi K2.6's failure rate was cut in half when reasoning was turned off. This ties directly into the idea that a model's chattiness predicts a higher rate of logit-bias-induced collapse. Since reasoning forces models to generate more text, it raises the likelihood of a model entering a repetitive loop. DeepSeek V4 Flash, however, goes against this claim since its failure rate with and without reasoning doesn't change. But, under more investigation DeepSeek's reasoning output contained very little content, which is consistent with the claimed mechanism as negligible tokens were generated during DeepSeek's reasoning. 

The third supporting point was established in Section 4.1. Generation length is the most reliable correlate of a model's failure rate. This is exactly what the mechanism predicts. The more tokens a model generates the more chances it has to enter a repetition loop, causing the chattiest models to collapse the most. 

This mechanism is proposed rather than directly verified. Token level probabilities were not accessible, meaning the claim cannot be directly demonstrated. 

## 5. Limitations

**Statistical**
- Only 5 models were used so the cross model correlations have wide confidence intervals that are not statistically established.
- Some correlations were calculated with fewer than 5 models due to the information not being disclosed. 
- Each unique test was only run 10 times so individual metrics may carry sampling variance. 

**Design**
- All models were provided by Fireworks AI so model behavior cannot be separated from provider specific choices, and the results have not been replicated on a different provider. 
- Minimax M2.7 was not able to turn off reasoning and required reasoning to function. 

**Interpretive**
- The mechanism is proposed, not proven. Without access to token level probabilities this mechanism can't be confirmed. 
- Many models have undisclosed properties that were not able to be tracked. It is unknown whether these properties have a more direct causal role in logit-bias-induced failure. 

## 6. Discussion & Conclusion

Logit bias induced collapse grows with bias magnitude and is more severe in models that generate more, and is replicated across languages and different tasks. While repetition/degeneration loops are a documented failure mode, logit bias is a controllable external trigger for that failure and generation length increases the likelihood of this trigger. The bias creates a higher likelihood of token irregularity, thus creating more chances for a model to enter a loop that it cannot terminate. If generation length is then also included, it further increases the chance that a model enters these loops by creating more tokens for the model to trip up on. Anyone applying logit bias to reasoning models should expect this catastrophic behavior, scaling with both the magnitude of the bias applied and the model's generation length. 

## References

Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). The Curious Case of Neural Text Degeneration. arXiv:1904.09751.

Xu, J., Liu, X., Yan, J., Cai, D., Li, H., & Li, J. (2022). Learning to Break the Loop: Analyzing and Mitigating Repetitions for Neural Text Generation. Advances in Neural Information Processing Systems 35 (NeurIPS 2022). arXiv:2206.02369.

Duan, Z., Pang, L., Wei, Z., Duan, W., Tian, Y., Xu, S., Deng, J., Yin, Z., & Cheng, X. (2026). Circular Reasoning: Understanding Self-Reinforcing Loops in Large Reasoning Models. arXiv:2601.05693.