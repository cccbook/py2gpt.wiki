# 從 Sigmoid 到 ReLU

如果神經網路中只有線性層 (Linear) ，那麼整個網路就只能做線性分割問題，於是連 XOR 這個簡單的功能都會學不起來

因此神經網路得加上《非線性層》，才能變得更強 ...

傳統神經網路的非線性層，通常用 Sigmoid 函數，其圖形與公式如下

$$
\sigma (x)={\frac {1}{1+e^{-x}}}
$$

![](https://upload.wikimedia.org/wikipedia/commons/thumb/8/88/Logistic-curve.svg/480px-Logistic-curve.svg.png)

