# Project 2: Technical Analysis - Explainability and Fairness of Machine Learning Models

## Project Overview
This project focuses on analyzing and comparing **2 machine learning models** using **2 explainability or fairness techniques**. You will examine model behavior, detect biases, or evaluate fairness across different models and techniques. The emphasis is on **comparative analysis and insightful findings** rather than extensive implementation from scratch.

**Group Work**: This is a group-based project (2-3 persons per group) or can be completed individually with a shorter report (4 pages instead of 6).

**Important Note**: You can use existing pre-trained models (e.g., ResNet, open-source LLMs like GPT-2, BERT, LLaMA) or simple models you build. The focus is on applying techniques and comparing results across models.

## Target Audience
This project is designed for students **with programming experience** from AI, computer science, data science, or related technical backgrounds.

## Learning Objectives
By completing this project, you will:
1. Apply 2 explainability or fairness techniques to machine learning models
2. Compare behavior and fairness across 2 different models
3. Understand the trade-offs between different explainability approaches and model architectures
4. Communicate technical findings effectively through visualizations and concise analysis
5. Collaborate effectively in a team environment (for group projects)

## Reference Resources

Some of the methods have been introduced in the class. Students can find more information from the AI Ethics course:
- **Stanford AI Ethics Course**: https://stanfordaiethics.github.io/syllabus.html

We recommend reviewing this course website before starting your project to understand application cases and technical standards for explainability and fairness methods.

## Project Requirements

### 1. Model Selection (Choose 2 Models)

You must select or build **2 different machine learning models** for comparison. The models should be different enough to provide interesting comparisons.

**Option A: Use Pre-trained Models** (Recommended)
Select 2 models from different categories:
- **Vision Models**: ResNet, VGG, EfficientNet, Vision Transformer (ViT)
- **Language Models**: BERT, GPT-2, RoBERTa, DistilBERT, small LLaMA variants
- **Tabular Models**: Pre-trained models on standard datasets (credit scoring, healthcare)

**Option B: Build Simple Models**
Build 2 different models for the same task:
- Different architectures (e.g., CNN vs. Transformer for images)
- Different model families (e.g., tree-based vs. neural network for tabular data)
- Same architecture with different training data or hyperparameters

**Comparison Dimensions**:
- Different model architectures (e.g., ResNet vs. ViT)
- Different model sizes (e.g., BERT-base vs. DistilBERT)
- Different training approaches (e.g., supervised vs. self-supervised)

**Deliverable**: 
- 2 working models (pre-trained or trained by you)
- Brief description of each model (1 paragraph each)
- Baseline performance metrics for both models
- Justification for why these 2 models are interesting to compare

### 2. Explainability or Fairness Techniques

You must use **2 techniques** from the following categories. You can use available code or implement it yourself. If you use the available code, you should provide in the appendix the detailed information about the library and how the method of choice is implemented. This is to show that you really master the method.

**IMPORTANT NOTE**: This project requires **advanced explainability techniques** that demonstrate deeper technical understanding. 
**Recommended Advanced Techniques**:
- **Saliency Maps** (Integrated Gradients, GradCAM, Smooth Gradients)
- **SP-LIME** (Submodular Pick LIME)
- **Testing with Concept Activation Vectors (TCAV)**
- **Concept Bottleneck Models (CBMs)**
- **Influence Functions**
- **Advanced Counterfactual Methods** (with constraints, diversity, robustness)

#### **Category A: Advanced Explainability Techniques**

**Technique 1: Saliency Maps / Gradient-Based Methods** [For Vision/Language Models]
- Implement multiple saliency techniques such as:
  - **Vanilla Gradients**: Compute gradients of output with respect to input
  - **Smooth Gradients**: Average gradients over noisy versions of input to reduce noise
  - **Integrated Gradients**: Integrate gradients along path from baseline to input
  - **GradCAM**: Generate class activation maps using gradients
- Compare which features/regions the 2 models focus on
- Analyze differences in attention patterns between models
- Evaluate stability and robustness of explanations across different inputs

**Libraries**: `captum` (PyTorch), `tf-explain` (TensorFlow)

**Technique 2: SP-LIME (Submodular Pick LIME)** [For Any Model Type]
- Extend basic LIME to select representative examples using submodular optimization
- Implement submodular pick algorithm to choose diverse and representative instances
- For each model, identify which instances best represent global behavior
- Compare the representative examples selected for each model
- Analyze coverage: do the selected examples cover different decision regions?

**Libraries**: `lime` (requires extending to implement SP-LIME functionality)

**Implementation Details**: You need to implement the submodular optimization algorithm (greedy selection with diminishing returns) on top of basic LIME explanations.

**Technique 3: Concept Activation Vectors (CAVs) / TCAV** [For Deep Learning Models]
- Define human-interpretable concepts (at least 3-5 concepts, e.g., "stripes", "texture", "color")
- Collect positive and negative examples for each concept
- Train linear classifiers to identify concepts in intermediate neural network layers
- Compute Concept Activation Vectors (CAVs) as the normal to the decision boundary
- Use TCAV (Testing with CAVs) to quantify how much each concept influences predictions
- Compare which concepts each model relies on and at which layers

**Libraries**: `captum` (includes TCAV implementation), or custom implementation

**Implementation Details**: Extract activations from intermediate layers, train linear classifiers for each concept, compute directional derivatives to measure concept sensitivity.

**Technique 4: Concept Bottleneck Models (CBMs)** [Advanced]
- Modify or build model architecture with an explicit concept bottleneck layer
- Architecture: Input → Concept Predictions → Task Predictions
- Train the model using multi-task learning (concept prediction + task prediction)
- Analyze which concepts the model learns and their accuracy
- Implement concept intervention: manually correct concept predictions and observe effect on final predictions
- Compare concept learning and intervention effectiveness across your 2 models

**Libraries**: Custom implementation or research code

**Implementation Details**: Requires defining concept labels (may need additional annotation), modifying model architecture, and implementing intervention mechanisms.

**Technique 5: Influence Functions** [Advanced]
- Implement influence functions to trace predictions back to training data
- Compute influence of each training point on test predictions using Hessian-vector products
- Identify most influential training samples for specific predictions
- Compare which training data points each model relies on most heavily
- Detect potentially harmful or mislabeled training samples
- Analyze differences in data reliance patterns between models

**Libraries**: `pytorch-influence-functions` or custom implementation

**Implementation Details**: Requires computing or approximating the Hessian matrix of the loss function, which can be computationally expensive. Consider using stochastic estimation or low-rank approximations.

**Method 6: Counterfactual Explanations (Advanced Implementation)**
- Implement diverse counterfactual generation (generate multiple different counterfactuals)
- Add constraints (e.g., monotonicity constraints, causal constraints)
- Implement robustness evaluation of counterfactuals
- Analyze actionability and realism of counterfactuals

**Libraries**: `dice-ml`, `alibi`, or custom implementation

**Key Analyses**:
- How to ensure diversity and coverage of counterfactuals?
- How do constraints affect counterfactual quality?
- How to evaluate counterfactual actionability?


#### **Category B: Fairness Techniques**

**Technique 7: Fairness Metrics Evaluation** [For Any Model Type]
- Measure fairness metrics (demographic parity, equalized odds, etc.) for both models
- Compare fairness across protected attributes (gender, race, age)
- Analyze fairness-accuracy trade-offs between models

**Libraries**: `fairlearn`, `aif360`

**Technique 8: Bias Detection and Subgroup Analysis** [For Any Model Type]
- Detect biases in model predictions across demographic groups
- Compare bias patterns between the 2 models
- Analyze sources of bias (data vs. model architecture)
- Perform detailed subgroup performance analysis

**Libraries**: `fairlearn`, `aif360`, custom analysis

**Key Analyses** (for whichever 2 techniques you choose):
- How do the 2 models differ in their behavior?
- Which model is more interpretable/fair?
- What insights do the techniques reveal about model differences?
- Are there trade-offs between the models (e.g., accuracy vs. fairness)?


### 3. Comparative Analysis

The core of this project is **comparing your 2 models** using your 2 chosen techniques.

**Required Comparisons**:

1. **Model Behavior Comparison**:
   - How do the 2 models make decisions differently?
   - Which features/regions do they focus on?
   - Are there systematic differences in their approaches?

2. **Performance vs. Interpretability/Fairness**:
   - Which model performs better on the task?
   - Which model is more interpretable or fair?
   - Are there trade-offs between accuracy and interpretability/fairness?

3. **Technique Effectiveness**:
   - Which technique is more informative for comparing models?
   - Do the 2 techniques reveal consistent or different insights?
   - What are the limitations of each technique?

**Deliverable**:
- Comparison tables and visualizations (at least 4)
- Side-by-side examples showing model differences
- Quantitative metrics comparing the models
- Written analysis of key findings (2-3 pages in report)

### 4. Final Report

**Report Structure**:

**CRITICAL**: This report should be **focused on comparative analysis and results**. Emphasize visualizations, comparisons, and concrete findings.

**For Group Projects (2-3 persons): 6 main pages + references + appendix**
**For Individual Projects: 4 main pages + references + appendix**

**Main Content (6 pages for groups, 4 pages for individuals)**:

1. **Abstract** (0.5 page)
   - Brief overview of models, techniques, and key findings
   - Main comparative insights

2. **Introduction and Motivation** (0.5-1 page)
   - Why compare these 2 models?
   - What questions are you trying to answer?
   - Brief description of each model and technique

3. **Methodology** (1-1.5 pages)
   - Model descriptions and setup
   - Technique implementations (brief, with key code snippets)
   - Experimental design for comparison
   - Datasets and evaluation metrics

4. **Comparative Results** (2.5-3 pages)
   - **This is the core of your report**
   - Side-by-side comparisons with visualizations
   - Quantitative comparison tables
   - Specific examples highlighting differences
   - Analysis of trade-offs (accuracy vs. interpretability/fairness)
   - At least 4-6 comparison visualizations

5. **Discussion and Conclusion** (0.5-1 page)
   - Key insights from the comparison
   - Which model is preferable and why?
   - Limitations of your analysis
   - Practical recommendations

**References** (not counted in page limit):
   - Cite papers, libraries, datasets, and pre-trained models used
   - Proper attribution for all external resources

**Appendix** (not counted in page limit):
   - **REQUIRED**: Technical details (hyperparameters, training details, etc.)
   - **REQUIRED**: Code snippets for key implementations
   - Additional visualizations and tables
   - Detailed experimental setup

- Implement multiple saliency map techniques:
  - **Vanilla Gradients**: Basic gradient saliency
  - **Smooth Gradients**: Smoothing gradients by adding noise
  - **Integrated Gradients**: Integrating gradients along a path
  - **GradCAM / GradCAM++**: Class activation mapping
- Compare results from different saliency map methods
- Analyze whether saliency maps capture meaningful features


## Resources and References

### Key Papers
- **Saliency Maps & Integrated Gradients**:
  - Sundararajan et al. (2017). "Axiomatic Attribution for Deep Networks." *ICML*.
  - Smilkov et al. (2017). "SmoothGrad: removing noise by adding noise." *ICML Workshop*.
  - Selvaraju et al. (2017). "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." *ICCV*.

- **SP-LIME**:
  - Ribeiro et al. (2016). "'Why Should I Trust You?': Explaining the Predictions of Any Classifier." *KDD*.

- **Concept Activation Vectors (CAVs/TCAV)**:
  - Kim et al. (2018). "Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)." *ICML*.

- **Concept Bottleneck Models**:
  - Koh et al. (2020). "Concept Bottleneck Models." *ICML*.

- **Influence Functions**:
  - Koh & Liang (2017). "Understanding Black-box Predictions via Influence Functions." *ICML*.

- **Counterfactual Explanations**:
  - Wachter et al. (2017). "Counterfactual Explanations without Opening the Black Box." *Harvard JL & Tech*.
  - Mothilal et al. (2020). "Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations." *FAT*.

### Online Resources
- **Stanford AI Ethics Course**: https://stanfordaiethics.github.io/syllabus.html
- **Captum Documentation**: https://captum.ai/
- **Interpretable ML Book**: https://christophm.github.io/interpretable-ml-book/


## Questions?

Contact the instructor or teaching assistants during office hours or via email.

---

**Note**: This project emphasizes **comparative analysis and insightful findings** over extensive implementation from scratch. You can use existing libraries and pre-trained models - focus on applying techniques effectively and drawing meaningful comparisons.

**Page limits are guidelines to ensure focused, high-quality work. We evaluate based on research value, logical reasoning, evidence-based insights, and presentation quality rather than strict length requirements.**
