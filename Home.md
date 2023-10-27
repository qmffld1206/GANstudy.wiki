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
Spectral normalization은 GAN학습을 안정화시키는 중요한 방법이다. 
batch normalization과 다른 normalization처럼 activation을 normalize하는 것과 달리 spectral normalization은 weight를 normalize한다.
이 normalization은 weight가 커지는것을 제한하는데 초점을 뒀다. 그래서 network가 1-Lipschitz constraint를 준수하는데 도움을 준다.
그래서 이건 3장에서 GAN을 배웠던 것처럼 안정적인 GAN학습에 효과적이다!

우리는 spectral normalization 이면의 잘 이해하려고 WGAN을 수정할거다.

WGAN의 discriminator(also known as the critic)은 1-Lipschtiz constaint를 만나게 하려고 prediction을 작은 숫자로 유지해야된다
WGAN은 가중치를 [-0.01, 0.01]로 naively하게 자릅니다.
이건 reliable한 방법이 아닌데 hyperparamgeter range를 clipping하는 fine-tune이 필요하다.
systematic하게 1-Lipschitz constraint를 강화하는 방법이라면 좋다.

hyperparameter. It would be nice if there was a systematic way to enforce the 1-Lipschitz
constraint without the use of hyperparameters, and spectral normalization is the tool we
need for that. In essence, spectral normalization normalizes the weights by dividing by
their spectral norms.