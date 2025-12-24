# Error Annotation Protocol

This document defines the annotation protocol for error type classification in the LLM self-correction experiments.

## 1. Error Type Definitions

### 1.1 Setup/Interpretation Error
**Definition**: The model misunderstands the problem or uses wrong initial information.

**Examples**:
- Misidentifying what the question is asking
- Using the wrong quantities from the problem
- Setting up equations with incorrect relationships
- Missing key constraints or conditions

**Annotation criterion**: The error appears in the first step(s) where the model frames the problem.

### 1.2 Logic Error
**Definition**: The model makes an incorrect logical inference or reasoning step.

**Examples**:
- Incorrect causal reasoning ("if A then B" applied wrongly)
- Wrong order of operations (doing step C before step B when B depends on A)
- Incorrect conditional reasoning
- Fallacious deduction

**Annotation criterion**: The mathematical operations are correct, but the reasoning chain is flawed.

### 1.3 Calculation Error
**Definition**: The model makes an arithmetic or computational mistake.

**Examples**:
- Addition errors (3 + 5 = 9)
- Multiplication errors (6 × 7 = 43)
- Decimal/fraction errors
- Unit conversion errors

**Annotation criterion**: The reasoning is correct, but the numerical computation is wrong.

## 2. First Error Step Identification

### Definition
The "first error step" is the earliest point in the solution where an error occurs that leads to the incorrect final answer.

### Protocol
1. Read the full solution from start to finish
2. Compare each step against what a correct solution would look like
3. Identify the FIRST step that contains an error (not the step where the error manifests as a wrong answer)
4. Record the step number (e.g., "Step 3")

### Edge Cases
- **Multiple independent errors**: Record the earlier one
- **Error in setup that propagates**: The setup is the error, not the propagation
- **Partial error**: If a step contains both correct and incorrect elements, consider it the error step

## 3. Annotation Process

1. **Annotator reads**: 
   - Question
   - Model's solution
   - Gold standard answer

2. **Annotator identifies**:
   - First error step (e.g., "Step 2")
   - Error type (Setup/Logic/Calculation)
   - Brief explanation (1-2 sentences)

3. **Format**:
```
Sample ID: gsm8k_123
First Error Step: Step 2
Error Type: CALCULATION
Explanation: Model computed 48 × 3 = 164 instead of 144.
```

## 4. Current Limitations

> **Note**: This study uses **single annotator** classification. We acknowledge this is a limitation for publication. For conference-ready work, a second annotator with inter-rater agreement (Cohen's Kappa) should be added.

## 5. Example Annotations

### Example 1: Calculation Error
**Question**: Tom buys 5 apples at $2 each. How much did he spend?
**Solution**: 
- Step 1: Tom buys 5 apples
- Step 2: Each apple costs $2
- Step 3: Total = 5 × 2 = 12  ← ERROR

**Annotation**:
- First Error Step: Step 3
- Error Type: CALCULATION
- Explanation: 5 × 2 = 10, not 12

### Example 2: Setup Error
**Question**: A store has 50 items. If 20% are sold, how many remain?
**Solution**:
- Step 1: The store has 50 items
- Step 2: We need to find 20% of 50 to add ← ERROR (should subtract)

**Annotation**:
- First Error Step: Step 2
- Error Type: SETUP
- Explanation: Misunderstood that items are sold (removed), not added

### Example 3: Logic Error
**Question**: If it takes 4 painters 3 hours to paint a house, how long for 6 painters?
**Solution**:
- Step 1: 4 painters → 3 hours
- Step 2: More painters means more time ← ERROR (inverse relationship)

**Annotation**:
- First Error Step: Step 2
- Error Type: LOGIC  
- Explanation: More painters means LESS time (inverse proportionality), not more
