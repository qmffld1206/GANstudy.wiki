# 8.Self-Attention for Image Generation
Trnasformer나 BERT, GPT-3처럼 유명한 NLP모델들이 많다. 이러한 모델들이 공통점이 있는데 그건 
self-attention module로 만들어진 transformer아키텍쳐를 사용한다는 점이다!, computer vision에 다양한 곳에서 사용된다.
self-attention을 사용하면 deep layer사용 안하고 important feature를 얻을 수 있다. 
StyleGan은 얼굴을 generate하기 좋다, 근데 imagenet은 좀 힘들다.
-> 얼굴은 눈, 코, 입있고 다 비슷한 형태에 위치도 비슷한데 imagenet은 1000개의 클래스로 분류되었으니 좀 더 복잡하다. 그래서
discriminator가 다양한 object에서 확실한 feature를 꺼낼 수 있어야 한다!!
이게 이제 self-attention이 사용될 수 있는 부분이다. 
conditional batch normalization 이랑 spectral normalizaion을 사용하면 Self-Attention GAN(SAGAN)이 class label의 것들을 잘  생성할 수 있다!

BigGAN을 만드는 기초로 SAGAN을 사용할거다. -> orthogonal regularization을 더하고, class embedding방법을 변경할거다.
BigGAN은 ProGAN-like 아키텍처를 사용하지 않아도 high-definition이미지들을 생성할 수 있고 class label conditioning image generation에서 SOTA이다.


## Spectral normalization
Spectral normalization is an important method to stabilize GAN training and it has
been used in a lot of recent state-of-the-art GANs. Unlike batch normalization or other
normalization methods that normalize the activation, spectral normalization normalizes
the weights instead. The aim of spectral normalization is to limit the growth of the
weights, so the networks adhere to the 1-Lipschitz constraint. This has proved effective in
stabilizing GAN training, as we learned in Chapter 3, Generative Adversarial Network.
We will revise WGANs to give us a better understanding of the idea behind spectral
normalization. The WGAN discriminator (also known as the critic) needs to keep its
prediction to small numbers to meet the 1-Lipschtiz constraint. WGANs do this by
naively clipping the weights to the range of [-0.01, 0.01].
This is not a reliable method as we need to fine-tune the clipping range, which is a
hyperparameter. It would be nice if there was a systematic way to enforce the 1-Lipschitz
constraint without the use of hyperparameters, and spectral normalization is the tool we
need for that. In essence, spectral normalization normalizes the weights by dividing by
their spectral norms.