from nsfw_detector import predict
import os
from PIL import Image
model = predict.load_model('/Users/angolh/Desktop/nsfw_test/mobilenet_v2_140_224/saved_model.h5')

'''
This is NSFW detector

Labels:
1. drawings - safe for work drawings (including anime)
2. hentai - hentai and pornographic drawings
3. neutral - safe for work neutral images
4. porn - pornographic images, sexual acts
5. sexy - sexually explicit images, not pornography

Source: 
https://pypi.org/project/nsfw-detector/
https://github.com/GantMan/nsfw_model
'''

img_name = 'nsfw.png'
test_img = Image.open(img_name)
# test_img.show()

# Predict single image
predict.classify(model, img_name) # print all category and probability
# print(predict.classify_test(model, img_name)[1])  # print the category with the highest probability
# print(predict.classify_test(model, img_name)[2])  # print the probability
# {'2.jpg': {'sexy': 4.3454722e-05, 'neutral': 0.00026579265, 'porn': 0.0007733492, 'hentai': 0.14751932, 'drawings': 0.85139805}}

# Predict multiple images at once
# predict.classify(model, ['/Users/bedapudi/Desktop/2.jpg', '/Users/bedapudi/Desktop/6.jpg'])
# {'2.jpg': {'sexy': 4.3454795e-05, 'neutral': 0.00026579312, 'porn': 0.0007733498, 'hentai': 0.14751942, 'drawings': 0.8513979}, '6.jpg': {'drawings': 0.004214506, 'hentai': 0.013342537, 'neutral': 0.01834045, 'porn': 0.4431829, 'sexy': 0.5209196}}

# Predict for all images in a directory
# predict.classify_test(model, '/Users/angolh/Desktop/nsfw_test/NSFW_data')
# predict.classify_dir(model, '/Users/angolh/Desktop/nsfw_test/NSFW_data')
