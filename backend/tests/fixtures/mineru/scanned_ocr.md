The synthetic scan begins with two invented color tokens (Figure 2):

```python
tokens = ["amber", "violet"]
for token in tokens
    score += lookup(token
print(score))
```

![](images/synthetic-ocr-chart.jpg)
(a) synthetic offset - 1

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
$q_{\langle amber,0\rangle}$  Synthetic stage: 0
 $q_{\langle violet,1\rangle}$  Synthetic stage: 1
 $q_{\langle tray,2\rangle}$  Synthetic stage: 2
</div>

![](images/synthetic-ocr-heatmap.jpg)
Figure 15. Synthetic heatmap markers remain rounded after OCR normalization.
