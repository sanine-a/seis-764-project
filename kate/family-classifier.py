print("importing dependencies...")
import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as pt
from dataloader import load_families, IMAGE_SIZE
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


BATCH_SIZE = 50
EPOCHS = 30
LEARNING_RATE = 8e-4
IMAGE_CHANNELS = 3
TRAIN = True

CONV_DIM = 5
CONV_SIZES = [ 3, 5, 7 ]
DENSE_SIZES = [ 200 ]
NUM_CLASSES = 111
CHECKPOINT_DIR = "checkpoint/family/"



print("loading image data...")
test_data, train_data, val_data, classnames = load_families()


def show_images():
	pt.figure(figsize=(10,10))
	for images, labels in train_data.take(1):
		for i in range(9):
			ax = pt.subplot(3, 3, i+1)
			pt.imshow(np.array(images[i]).astype("uint8"))
			pt.title(classnames[labels[i].numpy().argmax()])
			pt.axis("off")
	pt.savefig('plot.png', dpi=300)



def create_model():
	inputs = keras.Input(shape=IMAGE_SIZE + (IMAGE_CHANNELS,))

	# rescale from [0,255] -> [0,1]
	x = layers.Rescaling(1.0/255)(inputs)
	x = layers.Conv2D(CONV_SIZES[0], CONV_DIM, strides=2, padding="same")(x)
	x = layers.Activation("relu")(x)

	for size in CONV_SIZES[1:]:
		x = layers.Conv2D(size, CONV_DIM, strides=2, padding="same")(x)
		x = layers.Activation("relu")(x)
		x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

	x = layers.Flatten()(x)

	for size in DENSE_SIZES:
		x = layers.Dense(size, activation="relu")(x)

	outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
	return keras.Model(inputs=inputs, outputs=outputs)


def show_model(model):
	keras.utils.plot_model(model, show_shapes=True)



def train_model(model):
	callbacks = [
		keras.callbacks.ModelCheckpoint(CHECKPOINT_DIR+"epoch_{epoch}.keras"),
	]

	model.compile(
		optimizer = keras.optimizers.Adam(LEARNING_RATE),
		loss=keras.losses.CategoricalCrossentropy(),
		metrics=[keras.metrics.CategoricalAccuracy(name="acc")],
	)

	model.fit(
		train_data, 
		epochs=EPOCHS, 
		callbacks=callbacks, 
		validation_data=val_data
	)


def load_model():
	return keras.saving.load_model(CHECKPOINT_DIR + "epoch_{}.keras".format(EPOCHS))


def confusion(model, data):
	Yp = []
	Y = []
	for x, y in data:
		scores = model.predict_on_batch(x)
		Yp.append(np.argmax(scores, axis=1))
		Y.append(np.argmax(y, axis=1))
	Y = np.concatenate(Y)
	Yp = np.concatenate(Yp)
	return confusion_matrix(Y, Yp)


if TRAIN:
	print("training model...")
	model = create_model()
	show_model(model)
	train_model(model)
else:
	print("loading model...")
	model = load_model()
	show_model(model)

# def predict_image(img):
# 	img = keras.utils.load_img(img, target_size=IMAGE_SIZE, color_mode="grayscale")
# 	imga = keras.utils.img_to_array(img)
# 	imga = keras.ops.expand_dims(imga, 0)
# 	preds = model.predict(imga)
# 	print(preds)
# 
# # predict_image("Iris_Imgs/setosa/Img_1.jpg")
# # predict_image("Iris_Imgs/versicolor/Img_99.jpg")
# # predict_image("Iris_Imgs/virginica/Img_147.jpg")
# 
print("Training confusion")
cm = confusion(model, train_data)
acc = np.trace(cm)/np.sum(cm)
print(cm)
print("accuracy=", acc)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=train_data.class_names)
disp.plot()
pt.title("Training data (accuracy={})".format(acc))
pt.savefig('confusion-train.png', dpi=200)

print("Test confusion")
cm = confusion(model, test_data)
acc = np.trace(cm)/np.sum(cm)
print(cm)
print("accuracy=", acc)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=test_data.class_names)
disp.plot()
pt.title("Test data (accuracy={})".format(acc))
pt.savefig('confusion-test.png', dpi=200)

