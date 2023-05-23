# seq2seq 序列對序列模型

Google 在 2014 年於下列論文中提出了 seq2seq 序列對序列模型，企圖用循環神經網路來處理機器翻譯問題。

* [Sequence to Sequence Learning with Neural Networks (PDF)](https://arxiv.org/pdf/1409.3215.pdf)

該模型的想法如下圖所示

![](./img/seq2seq1.png)

更具體的實現，可以參考下文中 Keras 程式的寫法

* [A ten-minute introduction to sequence-to-sequence learning in Keras](https://blog.keras.io/a-ten-minute-introduction-to-sequence-to-sequence-learning-in-keras.html)

該文中的兩個圖片，分別示範了如何用 seq2seq 模型來學習處理 1. 加法 2. 翻譯 等問題。

1. 加法

![](./img/seq2seq2.png)

2. 翻譯

![](./img/seq2seq3.png)

## 參考文獻

* [Sequence to Sequence Learning with Neural Networks (PDF)](https://arxiv.org/pdf/1409.3215.pdf)
* [A ten-minute introduction to sequence-to-sequence learning in Keras](https://blog.keras.io/a-ten-minute-introduction-to-sequence-to-sequence-learning-in-keras.html)
* [神經機器翻譯理論與實作: Google Translate的神奇武器- Seq2Seq (I)](https://ithelp.ithome.com.tw/articles/10273377)
* [NLP From Scratch: Translation with a Sequence to Sequence Network and Attention](https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html)
