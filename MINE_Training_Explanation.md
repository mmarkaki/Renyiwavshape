# MINE Training and MI Values Explanation

## 🔍 **Understanding the Different MI Values in WavShape**

### 📊 **Two Types of MI Values**

In WavShape training, there are **two different types** of Mutual Information (MI) values that serve different purposes:

## 1. **Epoch-Level MI Values (Final Estimates)** 📈

### **What they are:**
- **Source**: Training log files (`wavshape.log`)
- **Format**: `====> Epoch: X Utility MI I(T(x); L(x)): Y`
- **Frequency**: One value per encoder epoch
- **Purpose**: **Final MI estimates** used for encoder training

### **How they're calculated:**
1. **MINE Training**: For each epoch, MINE models are trained to estimate MI
2. **Final Calculation**: After MINE training, the final MI estimate is calculated using the trained MINE model
3. **Encoder Update**: This final estimate is used to update the encoder parameters

### **Example from logs:**
```
[2025-07-30 17:08:09,758][root][INFO] - ====> Epoch: 0 Utility MI I(T(x); L(x)): 0.26714611
[2025-07-30 17:08:09,758][root][INFO] - ====> Epoch: 0 Privacy MI I(T(x); S(x)): 0.16556628
```

### **Interpretation:**
- **Utility MI**: How much information the encoded embeddings preserve about utility labels
- **Privacy MI**: How much information the encoded embeddings leak about privacy labels
- **Goal**: High utility MI, low privacy MI

---

## 2. **Step-Level MI Values (MINE Training Process)** 🔄

### **What they are:**
- **Source**: TensorBoard logs (`MINE_logs/utility_X/`, `MINE_logs/privacy_X/`)
- **Format**: MINE training steps within each epoch
- **Frequency**: Multiple values per epoch (MINE training iterations)
- **Purpose**: **MINE training process** visualization

### **How they're calculated:**
1. **MINE Loss**: `loss = -stats_network_score + second_term`
2. **MI Estimate**: `mi = -loss` (negative of the loss)
3. **Training**: MINE optimizes to maximize MI estimate

### **Example from TensorBoard:**
```
Step 0: mi = -0.001904 (negative - MINE starting)
Step 1: mi = -0.001469 (improving)
Step 100: mi = 0.123456 (positive - MINE converged)
Step 200: mi = 0.234567 (stable - MINE trained)
```

### **Why negative values at start:**
- **MINE Initialization**: Starts with random weights
- **Poor Estimates**: Initially produces negative MI estimates
- **Convergence**: Gradually learns to produce positive estimates
- **This is normal behavior** for MINE training

---

## 📊 **Visualization in Plots**

### **Left Plot: Final MI Estimates (Epoch-Level)**
- Shows the **final MI estimates** used for encoder training
- **X-axis**: Encoder epochs (0-49)
- **Y-axis**: Final MI values after MINE training
- **Purpose**: Shows how utility and privacy MI evolve during encoder training

### **Right Plot: MINE Training Process (Step-Level)**
- Shows the **MINE training process** across all epochs
- **X-axis**: MINE training steps (0-97,724)
- **Y-axis**: MINE estimates during training
- **Purpose**: Shows how MINE converges from negative to positive estimates

---

## 🎯 **Key Insights**

### **1. Negative Values are Normal**
- MINE starts with negative MI estimates
- Gradually converges to positive values
- This is expected behavior, not an error

### **2. Two Different Scales**
- **Epoch-level**: Final estimates (0.1-1.1 range)
- **Step-level**: MINE training process (-0.01 to 0.7 range)

### **3. Training Process**
1. **MINE Training**: Each epoch trains MINE models
2. **Final Estimation**: Calculate final MI using trained MINE
3. **Encoder Update**: Use final estimates to update encoder
4. **Repeat**: Next epoch with updated encoder

### **4. Success Metrics**
- **Utility MI**: Should increase over epochs (preserve utility)
- **Privacy MI**: Should stay low (protect privacy)
- **MINE Convergence**: Should converge to positive values

---

## 🔧 **Troubleshooting**

### **If you see:**
- **Negative epoch-level MI**: This would be concerning (not normal)
- **Negative step-level MI**: This is normal (MINE training)
- **No convergence**: MINE may need more training epochs
- **High privacy MI**: Encoder may not be protecting privacy well

### **Expected Behavior:**
- **Epoch 0**: Low utility MI (~0.2-0.4), low privacy MI (~0.1-0.2)
- **Epoch 25**: Higher utility MI (~0.8-1.0), still low privacy MI (~0.1-0.2)
- **Epoch 49**: High utility MI (~1.0-1.1), low privacy MI (~0.1-0.2)

---

## 📈 **Example from Latest Experiment**

### **Epoch-Level (Final Estimates):**
- **Final Utility MI**: 1.0744 ✅ (Excellent)
- **Final Privacy MI**: 0.1680 ✅ (Good protection)
- **Trend**: Both increasing (encoder learning)

### **Step-Level (MINE Training):**
- **Final MINE Utility**: 0.6559 ✅ (Converged)
- **Final MINE Privacy**: 0.2637 ⚠️ (Could be better)
- **Total Steps**: 97,724 (Across all epochs)

---

*This explanation helps clarify that the different MI values serve different purposes and that negative values in MINE training are normal and expected.* 