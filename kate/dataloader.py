import csv
import os
import numpy as np
import keras


SPECIES_METADATA_PATH = "dataset/species_metadata.csv"
IMAGE_METADATA_PATH = "dataset/plantnet300K_metadata.csv"
IMAGES_PATH = "dataset/images"

IMAGE_SIZE = (256,256)

def create_labels(class_key):
	next_id = 0
	key_labels = {}
	key_names = {}
	species_labels = {}
	with open(SPECIES_METADATA_PATH) as f:
		reader = csv.DictReader(f)
		for row in reader:
			key = row[class_key]
			if key not in key_labels:
				key_labels[key] = next_id
				key_names[next_id] = key
				next_id += 1
			species = row["species_id"]
			species_labels[species] = key_labels[key]
	image_labels = {}
	with open(IMAGE_METADATA_PATH, 'r', encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			name = row["PN_hash"]
			species = row["species_id"]
			label = species_labels[species]
			image_labels[name] = label
	def get_subset_labels(subset):
		def get_label(fname):
			name = os.path.splitext(fname)[0]
			return image_labels[name]
		def flat(nested):
			return [ x for sublist in nested for x in sublist ]
		integer_labels = flat([ 
			[int(get_label(fname)) for fname in files ] 
			for root, dirs, files in os.walk(IMAGES_PATH + "/" + subset) 
		])
		return integer_labels
	return get_subset_labels("test"), get_subset_labels("train"), get_subset_labels("val"), key_names
		

def load_key(key):
	test_labels, train_labels, val_labels, names = create_labels(key)
	test = keras.utils.image_dataset_from_directory(
		IMAGES_PATH + "/test",
		labels = test_labels,
		label_mode="categorical",
		shuffle=False,
		pad_to_aspect_ratio=True,
		image_size=IMAGE_SIZE,
	)
	train = keras.utils.image_dataset_from_directory(
		IMAGES_PATH + "/train",
		labels = train_labels,
		label_mode="categorical",
		shuffle=True,
		pad_to_aspect_ratio=True,
		image_size=IMAGE_SIZE,
	)
	val = keras.utils.image_dataset_from_directory(
		IMAGES_PATH + "/val",
		labels = val_labels,
		label_mode="categorical",
		shuffle=False,
		pad_to_aspect_ratio=True,
		image_size=IMAGE_SIZE,
	)
	return test, train, val, names


def load_families():
	return load_key("family")

def load_genera():
	return load_key("genus")

def load_species():
	return load_key("species_id")
