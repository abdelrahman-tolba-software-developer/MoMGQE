# **MoMQGE v2 — Learnable Precision Heterogeneous MoE**



Proposed architecture

Research design



أنا شايف إن الاختيارات دي مناسبة جداً للنسخة القادمة من MoMQGE، والأهم إنها تسمح لنا نختبر فرضية بحثية قوية:

**هل يمكن للـ Model أن يتعلم بنفسه أي Expert يحتاج إلى Precision أعلى، وأي Expert يستطيع العمل بكفاءة باستخدام Precision أقل؟**

هنبني المعمارية بحيث يكون عندنا قراران مستقلان:

1. الـ Router يختار أي Experts تعالج الـ Input.
2. الـ Precision Learner يتعلم مستوى Quantization المناسب لكل Expert.

والاختيار الثاني سيكون مستقلاً لكل Expert، وليس لكل Token.

اسم مقترح للنسخة:

**MoMQGE-LP: Learnable Precision Mixture of Quantized Gated Experts**

# **1. Architecture Overview**

الاختيارات التي اعتمدناها:

| Component              | Design                     |
| ---------------------- | -------------------------- |
| Expert architecture    | Existing MoMQGE Experts    |
| Router                 | Independent MLP Classifier |
| Routing                | Top-K                      |
| Precision granularity  | Per Expert                 |
| Precision choices      | Ternary / 2 / 4 / 8-bit    |
| Precision selection    | Learnable                  |
| Quantization           | QAT + STE                  |
| Master weights         | FP32                       |
| Precision optimization | Differentiable relaxation  |
| Load balancing         | Auxiliary loss             |

التصميم العام:

**Input Hidden States**

B × T × D

**MLP Router**

Dynamic

Select Experts

**Precision Learner**

Learnable

One precision per Expert

**Heterogeneous Expert Pool**

**Expert 1**

Ternary

**Expert 2**

2-bit

**Expert 3**

4-bit

**Expert 4**

8-bit

Illustrative allocation only. Actual precision is learned.

**Weighted Expert Aggregation**

**Next Token Prediction**

هناك تفصيلة مهمة: Precision Learner لا يحتاج أن يكون شبكة مستقلة كبيرة. في البداية يكفي أن يكون مجموعة Learnable Parameters صغيرة، واحدة لكل Expert.

# **2. Learnable Precision Controller**

هذه أهم إضافة في المعمارية.

حالياً عندك:

```
pool = "int8" if index < self.precise_experts else "ternary"
```

هنستبدل فكرة التحديد الثابت بجدول اختيارات:

```
PRECISION_CHOICES = [    "ternary",    "int2",    "int4",    "int8",]
```

كل Expert يحصل على أربعة Learnable Scores.

مثلاً:

**Example: Expert 1**

Illustrative softmax probabilities, not trained values.

**Ternary**

65%

**2-bit**

20%

**4-bit**

10%

**8-bit**

5%

نستخدم:

\\[ P(b|e)=Softmax(\alpha_e/\tau) \\]

حيث:

- \\(e\\): Expert index.
- \\(b\\): Precision choice.
- \\(\alpha_e\\): Learnable logits.
- \\(\tau\\): Temperature.

الـ Precision Learner يتعلم توزيع الاحتمالات لكل Expert.

**مهم:** هذا لا يعني أن كل Expert يغيّر Precision حسب الـ Token. الـ Precision هنا خاصية للـ Expert على مستوى الموديل.

## **3. Quantization Engine**

نحتاج Quantization Engine موحد يدعم المستويات الأربعة.

| Precision | Levels | الهدف                 |
| --------- | ------ | --------------------- |
| Ternary   | 3      |                       |
| 2-bit     | 4      | 4 quantization levels |
| 4-bit     | 16     | 16 levels             |
| 8-bit     | 256    | 256 levels            |

بالنسبة إلى Ternary، نحتفظ بالـ Abs-Mean Scaling الموجود عندك، ونستخدم Quantization مناسباً لبقية المستويات.

مثال مبسط للـ Symmetric Uniform Quantization:

\\[ q\_{\max}=2^{b-1}-1 \\]

\\[ s=\frac{\max(|W|)}{q\_{\max}} \\]

\\[ Q_b(W)=s\cdot clip(round(W/s),-q\_{\max},q\_{\max}) \\]

هذا المثال مناسب للمستويات 2/4/8-bit، مع ضرورة معالجة مستوى الصفر بشكل صحيح في 2-bit، واستخدام Scale مناسب لكل قناة إذا كان هذا هو تصميمك الحالي.

### **Implementation**

```
import torchimport torch.nn as nnimport torch.nn.functional as Fdef quantize_uniform_ste(weight, bits):    qmax = 2 ** (bits - 1) - 1    scale = (        weight.abs().amax(dim=-1, keepdim=True)        .clamp(min=1e-8) / qmax    )    quantized = (        torch.round(weight / scale)        .clamp(-qmax, qmax) * scale    )    # Straight Through Estimator    return weight + (quantized - weight).detach()def quantize_ternary_ste(weight):    alpha = weight.abs().mean(        dim=-1, keepdim=True    ).clamp(min=1e-8)    threshold = 0.7 * alpha    quantized = torch.where(        weight > threshold,
```

هذا Reference Implementation، وليس بديلاً مباشراً عن Quantizers الحالية عندك. لازم نطابق تفاصيل الـ Scaling والـ Tensor Dimensions والـ Activation Quantization مع `layers.py` قبل الدمج.

### **Precision Mixture**

أثناء التدريب نحتاج أن نجرب مستويات مختلفة بشكل Differentiable:

```
class LearnablePrecision(nn.Module):    PRECISIONS = ("ternary", "int2", "int4", "int8")    def __init__(self, num_experts, temperature=2.0):        super().__init__()        self.precision_logits = nn.Parameter(            torch.zeros(num_experts, 4)        )        self.temperature = temperature    def probabilities(self):        return F.softmax(            self.precision_logits / self.temperature,            dim=-1        )    def quantize(self, weight, expert_id):        probs = self.probabilities()[expert_id]        candidates = [            quantize_by_precision(weight, p)            for p in self.PRECISIONS
```

الآن كل Expert لديه Precision Distribution قابل للتعلم.

مثلاً:

```
Expert 0 -> [0.80, 0.10, 0.07, 0.03]
Expert 1 -> [0.05, 0.15, 0.30, 0.50]
Expert 2 -> [0.20, 0.60, 0.15, 0.05]
```

لكن هناك تحذير مهم جداً:

هذا الـ Soft Mixture يحسب Quantized Branches الأربعة لكل Expert، وبالتالي يزيد تكلفة التدريب. كما أن المزج بين الأوزان المكممة ليس تنفيذاً فعلياً لـ 2-bit أو 4-bit.

نستخدمه كمرحلة بحثية لتعلم الاختيار، ثم ننتقل إلى Hard Precision Selection.

# **4. MLP Router**

أنا أؤيد استخدام MLP Classifier مستقل، لكن مش لازم يكون كبيراً.

نبدأ بـ:

\\[ D \rightarrow 256 \rightarrow 128 \rightarrow N\_{experts} \\]

```
class MoMQGERouter(nn.Module):    def __init__(        self,        hidden_size,        num_experts,        router_hidden=256    ):        super().__init__()        self.network = nn.Sequential(            nn.Linear(hidden_size, router_hidden),            nn.GELU(),            nn.Linear(router_hidden, 128),            nn.GELU(),            nn.Linear(128, num_experts)        )    def forward(self, hidden_states):        logits = self.network(hidden_states)        return logits
```

لاحظ أننا نرجع `logits` وليس Softmax مباشرة؛ لأننا سنحتاجها لحساب Top-K والـ Routing Loss.

## **Top-K Routing**

```
def route_tokens(router_logits, top_k=2):    probs = torch.softmax(router_logits, dim=-1)    top_probs, top_indices = torch.topk(        probs,        k=top_k,        dim=-1    )    # Normalize selected probabilities    top_probs = top_probs / top_probs.sum(        dim=-1,        keepdim=True    ).clamp(min=1e-8)    return top_indices, top_probs
```

**لماذا Top-2؟**

لأننا نريد أن نتيح للـ Router دمج مساهمات أكثر من Expert.

لكن Top-2 مجرد نقطة بداية. يجب مقارنته مع Top-1 في نفس ظروف التدريب.

هناك نقطة أخرى: Top-K selection نفسه غير قابل للاشتقاق عند تغيير الـ Indices، لكن الـ Selected Weights تظل قابلة للاشتقاق. لذلك سنحتاج Warmup أو Routing Exploration حتى لا يُحرم Experts من التدريب في البداية.

# **5. Loss Function: قلب المعمارية الجديدة**

لا يكفي أن نستخدم Cross Entropy فقط.

نحتاج Objective يجمع بين جودة التوقع وتوازن Experts وميزانية Precision.

\\[ \mathcal{L}\_{total} = \mathcal{L}\_{LM} +\lambda\_{bal}\mathcal{L}\_{bal} +\lambda\_{z}\mathcal{L}\_{z} +\lambda\_{budget}\mathcal{L}\_{budget} \\]

## **A. Language Modeling Loss**

\\[ \mathcal{L}\_{LM} = CE(\text{logits},\text{targets}) \\]

هذا هو الهدف الأساسي، ولا نريد أن نضحي به لمجرد تقليل Precision.

## **B. Load Balancing Loss**

نستخدم توزيع الـ Routing الفعلي واحتمالات الـ Router لتجنب Expert Collapse.

من الخيارات المناسبة صيغة Switch-style balancing:

\\[ L\_{bal}=N\sum_i f_i P_i \\]

حيث:

- \\(N\\): عدد Experts.
- \\(f_i\\): نسبة Tokens التي تم توجيهها إلى Expert \\(i\\).
- \\(P_i\\): متوسط Router Probability للـ Expert.

يجب أن نحسب `f_i` من قرارات التوجيه الفعلية، مع الانتباه إلى أن هذا الجزء لا يوفر Gradient مفيداً للـ Router بمفرده؛ دور \\(P_i\\) مهم في توفير المسار التفاضلي.

## **C. Router Z-Loss**

لتجنب تضخم Router Logits:

\\[ L_z = mean((logsumexp(z))^2) \\]

## **D. Precision Budget Loss**

هنا الجزء الجديد.

نحدد التكلفة النظرية لكل اختيار:

```
PRECISION_COSTS = [1.585, 2, 4, 8]
```

الـ Ternary تكلفته النظرية \\(\log_2(3)\\)، وليس بالضرورة مساحة التخزين الفعلية؛ فالتخزين العملي قد يحتاج Packing.

متوسط Precision المتوقع:

\\[ B_e=\sum_b P(b|e)c_b \\]

ثم نستخدم Budget Penalty:

\\[ L\_{budget} = \left( \sum_e u_e B_e - B\_{target} \right)^2 \\]

حيث \\(u_e\\) هو وزن استخدام Expert.

مثلاً لو أردت متوسط تكلفة 3 bits تقريباً، تستطيع جعل الـ Precision Learner يحاول تحقيق هذا الهدف دون أن يجبر كل Experts على نفس الدقة.

**نقطة مهمة:** لا نريد استخدام Budget Loss بقوة في البداية؛ لأنه قد يدفع النظام لاختيار دقة أقل حتى لو أضر ذلك بجودة التوقع.

# **6. Training Strategy**

أنا لا أنصح بتدريب كل المكونات بكامل الحرية من أول خطوة.

أقترح أربع مراحل.

1. **Stage 1 — Expert Warmup**

   Initial training
   - تدريب كل Experts على بيانات متنوعة.
   - استخدام QAT لكل مستويات Precision.
   - عدم الاعتماد على Top-K Router وحده.
   - إبقاء Precision Distribution شبه متساوٍ في البداية.

   الهدف: منع Experts من البدء بتمثيلات ضعيفة بسبب عدم وصول Gradient.
2. **Stage 2 — Router Learning**

   Routing training
   - تفعيل MLP Router.
   - تفعيل Top-2.
   - مراقبة Expert Utilization.
   - تقليل الاعتماد على التوجيه العشوائي تدريجياً.

   الهدف: تعليم Router أي Experts تساعد في التنبؤ.
3. **Stage 3 — Precision Learning**

   Learnable precision
   - تفعيل Precision Logits.
   - تخفيض Temperature تدريجياً.
   - إضافة Precision Budget Loss بوزن صغير.
   - الاستمرار في تحديث Master Weights.

   الهدف: تعلم توزيع Precision مناسب لكل Expert.
4. **Stage 4 — Hardening**

   Deployment preparation
   - اختيار Precision الأعلى احتمالاً لكل Expert.
   - إزالة Soft Mixture.
   - إعادة تقييم الموديل باستخدام Quantization الفعلية.
   - Fine-tune بعد Hard Selection عند الحاجة.

   الهدف: الانتقال من Fake Quantization إلى نموذج قابل للنشر بتمثيل منخفض الدقة.

## **Suggested experimental schedule**

هذه ميزانية تجريبية مقترحة وليست أرقاماً مثبتة:

| Stage              | Steps   | Precision                   |
| ------------------ | ------- | --------------------------- |
| Warmup             | 1K      | Soft / fixed initialization |
| Router             | 2K      | Soft                        |
| Precision learning | 5K      | Soft + budget               |
| Hardening          | 2K      | Hard                        |
| **Total**          | **10K** |                             |

يمكنك استخدام 200K Stories وVariant C وSeed 0 للمقارنة مع الـ Baseline الحالي.

# **7. Integrating Precision into Expert Layers**

دي أهم نقطة عند تحويل التصميم إلى كود حقيقي.

بدلاً من أن يكون الـ Expert نفسه مسؤولاً عن معرفة Precision ثابتة:

```
class Expert(nn.Module):    def __init__(self, hidden_size, precision):        ...
```

نريد فصل الـ Expert عن الـ Precision Controller:

```
class Expert(nn.Module):    def __init__(self, hidden_size):        super().__init__()        self.fc1 = nn.Linear(hidden_size, hidden_size * 4)        self.fc2 = nn.Linear(hidden_size * 4, hidden_size)    def forward(self, x, precision_controller, expert_id):        ...
```

الفكرة أن الـ Expert يمتلك FP32 Master Weights، والـ Precision Controller يحدد كيف يتم استخدامها.

لكن لا تمرر Controller إلى كل Linear Layer بشكل يدوي في النسخة النهائية؛ الأفضل أن يكون عندك QuantizedLinear abstraction أو Context خاص بالـ Expert.

### **Architecture sketch**

```
class MoMQGE(nn.Module):    def __init__(        self,        hidden_size,        num_experts,        top_k=2    ):        super().__init__()        self.num_experts = num_experts        self.top_k = top_k        self.router = MoMQGERouter(            hidden_size,            num_experts        )        self.precision = LearnablePrecision(            num_experts        )        self.experts = nn.ModuleList([            Expert(hidden_size)            for _ in range(num_experts)        ])    def forward(self, hidden_states):        original_shape = hidden_states.shape        flat = hidden_states.reshape(            -1, original_shape[-1]
```

هذا Skeleton يوضح تدفق البيانات فقط. قبل استخدامه في التدريب، يجب مراجعة تنفيذ الـ Dispatch والـ Aggregation بعناية، خصوصاً لو لديك أكثر من Expert مختار لنفس Token.

كذلك، إذا كانت لديك Residual Connections أو Shared Experts في المعمارية الأصلية، يجب الاحتفاظ بها.

## **8. تصحيح مهم في Quantization**

هناك تفصيلة رياضية لا أريد أن نفوتها.

في الـ 2-bit signed quantization، لا يكفي استخدام:

```
qmax = 2 ** (bits - 1) - 1
```

لأن ذلك يعطي `qmax=1`، وبالتالي المستويات `{ -1, 0, +1 }` فقط، وليس أربعة مستويات.

الأصح استخدام:

\\[ q\_{min}=-2^{b-1} \\]

\\[ q\_{max}=2^{b-1}-1 \\]

وبالتالي يكون لديك 4 مستويات في 2-bit:

\\[ \\{-2,-1,0,+1\\} \\]

مع مراعاة أن هذا التمثيل غير متماثل حول الصفر.

أيضاً يجب أن نفرّق بين ثلاثة أشياء:

- Quantization levels.
- Effective information bits.
- Actual packed storage bits.

وجود Fake Quantization في Forward Pass لا يحقق توفيراً فعلياً في الذاكرة أو زمن التنفيذ.

# **9. Training Loop المقترح**

الآن نجمع كل المكونات:

```
for step in range(total_steps):    model.train()    input_ids, target_ids = get_batch()    # 1. Forward    logits, aux = model(        input_ids,        return_aux=True    )    # 2. Main language modeling loss    lm_loss = F.cross_entropy(        logits[:, :-1].reshape(-1, vocab_size),        target_ids[:, 1:].reshape(-1),        ignore_index=PAD_ID    )    # 3. Routing balance    balance_loss = aux["balance_loss"]    # 4. Router stability    z_loss = aux["router_z_loss"]    # 5. Precision budget    budget_loss = aux["precision_budget_loss"]    # 6. Total objective    loss = (
```

ملاحظة: المثال يفترض أن `model` يعيد logits على مستوى الـ Vocabulary، وأن Targets مجهزة بطريقة متوافقة مع الـ Causal LM. يجب ألا نعمل Shift مرتين؛ راجع طريقة تجهيز الـ Targets الموجودة عندك.

## **10. Optimizer Parameter Groups**

أنصحك بفصل Learning Rates الخاصة بالمكونات.

```
optimizer = torch.optim.AdamW(    [        {            "params": expert_parameters,            "lr": 2e-4,            "weight_decay": 0.1,        },        {            "params": router_parameters,            "lr": 1e-4,            "weight_decay": 0.01,        },        {            "params": precision_parameters,            "lr": 5e-3,            "weight_decay": 0.0,        },    ],    betas=(0.9, 0.95))
```

دي نقطة بداية تجريبية، وليست قيم نهائية.

الـ Precision Parameters عددها صغير، لكن ممكن تتغير بسرعة، ولذلك يجب مراقبة استقرارها.

كمان لا تجعل Temperature تنخفض بسرعة قبل أن يحصل كل Expert على تدريب كافٍ.

# **11. Experiments: كيف نثبت أن الفكرة نجحت؟**

لازم نعمل مقارنة عادلة بين خمس تجارب:

| Run      | Router   | Precision          |
| -------- | -------- | ------------------ |
| Baseline | Original | Fixed              |
| E1       | MLP      | Fixed              |
| E2       | MLP      | Learnable          |
| E3       | MLP      | Learnable + Budget |
| E4       | MLP      | Hard-selected      |

كل التجارب بنفس:

- Dataset split.
- Tokenizer.
- Variant C.
- Training tokens.
- Initialization seed قدر الإمكان.

ونقيس النتائج التالية:

**Evaluation Dashboard**

المؤشرات التي يجب تسجيلها في كل Checkpoint.

| Metric                 | What it tells us    |
| ---------------------- | ------------------- |
| Validation Perplexity  | جودة اللغة          |
| Expert Utilization     | توازن الاستخدام     |
| Precision Distribution | الاختيارات المتعلمة |
| Router Entropy         | درجة تركّز التوجيه  |
| Precision Entropy      | مدى حسم Precision   |
| Gradient Norm / Expert | جودة وصول Gradients |
| Actual Model Size      | تكلفة التخزين       |
| Tokens/sec             | سرعة التنفيذ        |
| Peak VRAM              | تكلفة التدريب       |

وأهم اختبار بحثي:

**هل MoMQGE-LP يحقق Validation Quality قريبة من INT8 Baseline، مع متوسط Precision أقل؟**

ده هو الاختبار الذي سيحدد قيمة الفكرة، وليس مجرد أن Precision Learner اختار Ternary لبعض Experts.

# **12. أهم المخاطر التي يجب ألا نتجاهلها**

في رأيي هناك 5 مخاطر بحثية:

1. **Precision Collapse:** كل Experts تختار INT8 لأن دقته أعلى.
2. **Expert Collapse:** الـ Router يستخدم Expert واحداً باستمرار.
3. **Gradient starvation:** Experts لا تستقبل Gradients كافية.
4. **Soft-to-hard gap:** النتائج الجيدة أثناء Soft Mixture تختفي بعد اختيار Precision نهائي.
5. **Fake quantization illusion:** نعتقد أننا وفرنا ذاكرة بينما Master Weights ما زالت FP32.

خصوصاً رقم 4: لا نعتبر التجربة ناجحة حتى نعيد تقييم الموديل بعد Hard Selection باستخدام Quantization الفعلية.

## **13. قرارات التصميم النهائية**

**MoMQGE-LP v2**

Proposed specification

| Component            | Decision                      |
| -------------------- | ----------------------------- |
| Router               | Independent MLP               |
| Router output        | Expert logits                 |
| Routing              | Top-2 initially               |
| Precision controller | Per-expert learnable logits   |
| Precision choices    | Ternary, 2, 4, 8-bit          |
| Quantization         | QAT + STE                     |
| Master weights       | FP32                          |
| Precision learning   | Softmax relaxation            |
| Load balancing       | Switch-style auxiliary loss   |
| Budget               | Expected precision constraint |
| Final deployment     | Hard precision selection      |

**Research hypothesis**

Can heterogeneous experts learn their own optimal quantization precision while maintaining language modeling quality under a constrained precision budget?

## **14. كيف نبدأ التنفيذ في مشروعك؟**

أنا لا أنصح بكتابة Architecture جديدة بالكامل قبل مراجعة الـ implementation الحالي. نريد الحفاظ على الأشياء التي تعمل بالفعل في MoMQGE.

أحتاج الملفات التالية:

| File         | لماذا؟                      |
| ------------ | --------------------------- |
| `moe.py`     | Expert pools وRouting       |
| `layers.py`  | Quantization وLinear Layers |
| `ste.py`     | Gradient implementation     |
| `trainer.py` | Training Loop               |
| `schema.py`  | Configuration               |
| `config.py`  | Variant C وHyperparameters  |

**خطة التنفيذ ستكون:**

1. إنشاء `LearnablePrecisionController`.
2. تعديل Quantization Layers لدعم أربعة مستويات.
3. استبدال Router الحالي بـ MLP مع الحفاظ على واجهة MoE.
4. إضافة Precision Budget وRouting Auxiliary Loss.
5. إضافة Metrics وCheckpointing للـ Precision Parameters.
6. تشغيل Baseline وMoMQGE-LP ومقارنة النتائج.

وأريد التأكيد على قرار مهم: سنحتفظ بالنسخة الحالية كـ Baseline، وننفذ v2 في Branch منفصل، حتى لا نخسر أي نتيجة سابقة.

**رأيي البحثي:** أقوى جزء في الفكرة ليس مجرد إضافة Learnable Bit-width، بل جعل الـ Experts تتعلم مستويات تمثيل مختلفة، بينما يتعلم الـ Router متى يستفيد من كل Expert. لو أثبتنا أن ده يحافظ على جودة اللغة مع تقليل التكلفة الفعلية، سيكون عندنا اتجاه بحثي يستحق التطوير والنشر.