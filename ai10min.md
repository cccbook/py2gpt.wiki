# 十分鐘看懂現代 AI

ChatGPT 的出現令人突然發現 AI 技術竟然如此強大 ...

這樣強大的技術，並非突然發生的，而是醞釀了七十年

AI 的最核心觀念是優化 (Optimization) ， 優化的目標是損失函數 (Loss Function) ，而優化的演算法是 梯度下降法 (Gradient Descendent) ...

想理解《梯度下降法》請務必看完下列文章

* [從微分到梯度下降法](https://github.com/cccbook/py2gpt/wiki/grad)

但是上述的梯度下降法，採用《數值偏微分》的方式計算梯度，速度很慢。

如果採用《反傳遞算法》計算《偏微分與梯度》，那麼就會快上 n 倍 (n 是該損失函數的所有參數數量，也就是計算網路的參數數量)

Karpathy 的 micrograd 專案用非常精簡的程式碼，實作了一個梯度引擎，請參考下列文章

* [反傳遞演算法](https://github.com/cccbook/py2gpt/wiki/backProp)
    * [micrograd 的梯度引擎](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py)

Geoffrey Hinton 在 1986 年和他的老師一起《重新發明》了反傳遞演算法，讓神經網路的計算快上很多，奠定了現代 AI 的基礎，這個算法一直用到現在，仍然是 AI 當中最重要的算法。

1998 年 Yan LeCun 與 Yoshua Bengio 等人發表了 LeNet ，提出了卷積神經網路 CNN 的觀念，在影像辨識領域效果很好，想理解這類網路請參考下列文章

* [CNN 卷積神經網路](cnn)

2018 年，圖靈獎頒獎給 Geoffrey Hinton, Yan LeCun, Yoshua Bengio 等三人，這是圖靈獎首次頒獎給《神經網路領域的研究者》 (也是到目前為止唯一的一次)。






## 參考文獻

* [A Neural Probabilistic Language Model](), Yoshua Bengio et. al.



