雖然 ChatGPT , Claude 這類的 LLM 很有用，但是背後的理論是個謎

LLM 可以看成一個『容錯的語料壓縮技術』，就像 JPEG 一樣。

但是因為容錯，所以不需要是無損壓縮，因此和 Kolmogorov complexity 所說的壓縮是不同的。

所以像 Ilya 將 LLM 類比為 Kolmogorov complexity 時，必須要注意機率式壓縮的這個特性。

如果從『高階馬可夫模型』來進行理論分析，或許會有些數學結果出來。

我想未來有可能會有『高階馬可夫模型的機率式 Kolmogorov Complexity 壓縮分析』這樣的數學出現 ...

## 結果

我問 ChatGPT ，果然有這樣的研究

* [Theory and Applications of Probabilistic Kolmogorov Complexity](https://ar5iv.org/html/2205.14718), Zhenjian Lu, Igor C. Oliveira.
    * https://arxiv.org/abs/2205.14718


* ChatGPT 對話
    * https://chatgpt.com/c/674fb688-e8f8-8012-98e8-b23458de97a2
    * https://chatgpt.com/share/674fb840-5388-8012-9ec8-fd15407d9519

## 該論文簡介

《Theory and Applications of Probabilistic Kolmogorov Complexity》（機率 Kolmogorov 複雜度的理論與應用）文章探索了 Kolmogorov 複雜度在機率化環境下的擴展，目的是更好地理解和應用於隨機化計算和壓縮。

### 核心內容
1. **機率表示（Probabilistic Representation）**  
   機率 Kolmogorov 複雜度（PKC）的關鍵概念是一種描述資料的隨機程序表示方式。給定輸入 \( x \)，可以透過隨機化算法生成壓縮表示 \( M \)，使得對於大多數隨機輸入 \( r \)，程序 \( M(r) \) 以高機率輸出 \( x \)。這與傳統的 Kolmogorov 複雜度（以確定性程序表示資料）不同。

2. **理論意義**  
   - PKC 容許重建中的小概率錯誤，適用於需要容錯的壓縮場景。
   - 可以處理傳統 Kolmogorov 複雜度無法涵蓋的隨機資料結構，並提供對壓縮和學習的改進見解。

3. **應用與問題**  
   - **壓縮效率**：使用 PKC 表示資料，如質數，可達到比傳統 Kolmogorov 複雜度更低的描述長度。
   - **學習與計算**：PKC 的方法被用於改善學習理論中的證明，並在某些情況下提供無條件的結果。
   - **計算難度**：研究證明判定一個字符串是否有機率壓縮表示是一個計算上困難的問題。

4. **開放問題與挑戰**  
   文章提出了多個研究問題，包括：
   - 如何有效計算機率壓縮。
   - 是否存在不可壓縮的字符串，及其應用。
   - 如何將 PKC 的結果應用於加密理論和隨機化算法的效率提升。

### 文章結構
文章系統性地探討 PKC 的基本理論、應用範例以及與傳統 Kolmogorov 複雜度的對比，並在壓縮理論和學習理論間建立連結。

### 詳細內容
完整文章可以參考 [[arXiv 原文](https://ar5iv.org/html/2205.14718)](https://ar5iv.org/html/2205.14718)【8】。該文提供了詳細的數學框架和應用，適合深入研究壓縮和隨機計算的讀者。

## 更多論文

* [The No Free Lunch Theorem, Kolmogorov Complexity,
and the Role of Inductive Biases in Machine Learning](https://arxiv.org/pdf/2304.05366)

