### 将VOC格式的数据集转换为YOLO格式的数据集的脚本 ###

import xml.etree.ElementTree as ET
import pickle
import os
from os import listdir, getcwd
from os.path import join
import random
from shutil import copyfile

# 定义类别列表和训练集比例
classes=['red','yellow','blue','white','orange','black','person']
TRAIN_RATIO = 80

# 定义清除隐藏文件的函数
def clear_hidden_files(path):
    dir_list = os.listdir(path)
    for i in dir_list:
        abspath = os.path.join(os.path.abspath(path), i)
        if os.path.isfile(abspath):
            if i.startswith("._"):
                os.remove(abspath)
        else:
            clear_hidden_files(abspath)

# 定义坐标转换函数
def convert(size, box):
    dw = 1./size[0]
    dh = 1./size[1]
    x = (box[0] + box[1])/2.0
    y = (box[2] + box[3])/2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x*dw
    w = w*dw
    y = y*dh
    h = h*dh
    return (x,y,w,h)

# 定义转换注释的函数
def convert_annotation(image_id):
    in_file = open('VOCdevkit/VOC2007/Annotations/%s.xml' %image_id)
    out_file = open('VOCdevkit/VOC2007/YOLOLabels/%s.txt' %image_id, 'w')
    tree=ET.parse(in_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    for obj in root.iter('object'):
        difficult = obj.find('difficult').text
        cls = obj.find('name').text
        if cls not in classes or int(difficult) == 1:
            continue
        cls_id = classes.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
        bb = convert((w,h), b)
        out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')
    in_file.close()
    out_file.close()

### 设置工作目录和路径 ###
# 获取当前工作目录
wd = os.getcwd()
data_base_dir = os.path.join(wd, "VOCdevkit/")  #数据库的基础目录
if not os.path.isdir(data_base_dir):
    os.mkdir(data_base_dir)
work_sapce_dir = os.path.join(data_base_dir, "VOC2007/")  #工作空间目录
if not os.path.isdir(work_sapce_dir):
    os.mkdir(work_sapce_dir)
annotation_dir = os.path.join(work_sapce_dir, "Annotations/")  #注释文件目录
if not os.path.isdir(annotation_dir):
        os.mkdir(annotation_dir)
clear_hidden_files(annotation_dir)
image_dir = os.path.join(work_sapce_dir, "JPEGImages/")   #图像文件目录
if not os.path.isdir(image_dir):
        os.mkdir(image_dir)
clear_hidden_files(image_dir)
yolo_labels_dir = os.path.join(work_sapce_dir, "YOLOLabels/")   #YOLO标签文件目录
if not os.path.isdir(yolo_labels_dir):
        os.mkdir(yolo_labels_dir)
clear_hidden_files(yolo_labels_dir)
yolov5_images_dir = os.path.join(data_base_dir, "images/")  #YOLOv5图像文件目录
if not os.path.isdir(yolov5_images_dir):
        os.mkdir(yolov5_images_dir)
clear_hidden_files(yolov5_images_dir)
yolov5_labels_dir = os.path.join(data_base_dir, "labels/")  #YOLOv5标签文件目录
if not os.path.isdir(yolov5_labels_dir):
        os.mkdir(yolov5_labels_dir)
clear_hidden_files(yolov5_labels_dir)
yolov5_images_train_dir = os.path.join(yolov5_images_dir, "train/")   #YOLOv5训练图像文件目录
if not os.path.isdir(yolov5_images_train_dir):
        os.mkdir(yolov5_images_train_dir)
clear_hidden_files(yolov5_images_train_dir)
yolov5_images_test_dir = os.path.join(yolov5_images_dir, "val/")   #YOLOv5验证图像文件目录
if not os.path.isdir(yolov5_images_test_dir):
        os.mkdir(yolov5_images_test_dir)
clear_hidden_files(yolov5_images_test_dir)
yolov5_labels_train_dir = os.path.join(yolov5_labels_dir, "train/")   #YOLOv5训练标签文件目录
if not os.path.isdir(yolov5_labels_train_dir):
        os.mkdir(yolov5_labels_train_dir)
clear_hidden_files(yolov5_labels_train_dir)
yolov5_labels_test_dir = os.path.join(yolov5_labels_dir, "val/")   #YOLOv5验证标签文件目录
if not os.path.isdir(yolov5_labels_test_dir):
        os.mkdir(yolov5_labels_test_dir)
clear_hidden_files(yolov5_labels_test_dir)

# 创建用于存储训练集和测试集图片路径的文件
train_file = open(os.path.join(wd, "yolov5_train.txt"), 'w')
test_file = open(os.path.join(wd, "yolov5_val.txt"), 'w')
train_file.close()
test_file.close()
train_file = open(os.path.join(wd, "yolov5_train.txt"), 'a')
test_file = open(os.path.join(wd, "yolov5_val.txt"), 'a')

# 获取图片文件列表并生成随机概率值
list_imgs = os.listdir(image_dir) # list image files
prob = random.randint(1, 100)
print("list_imgs:",len(list_imgs))
print("Probability: %d" % prob)

# 构建图片、注释和标签文件的路径
for i in range(0,len(list_imgs)):
    path = os.path.join(image_dir,list_imgs[i])  
    if os.path.isfile(path):   # 判断路径是否为文件
        image_path = image_dir + list_imgs[i]
        voc_path = list_imgs[i]
        # 使用os.path.splitext函数分离图片文件名中的文件名和扩展名，分别赋值给nameWithoutExtention和extention
        (nameWithoutExtention, extention) = os.path.splitext(os.path.basename(image_path))  
        # 使用os.path.splitext函数分离voc_path中的文件名和扩展名，分别赋值给voc_nameWithoutExtention和voc_extention
        (voc_nameWithoutExtention, voc_extention) = os.path.splitext(os.path.basename(voc_path))
        # 构建注释文件名为nameWithoutExtention + '.xml'和注释文件的完整路径
        annotation_name = nameWithoutExtention + '.xml'
        annotation_path = os.path.join(annotation_dir, annotation_name)
        # 构建标签文件名为nameWithoutExtention + '.txt'和标签文件的完整路径
        label_name = nameWithoutExtention + '.txt'
        label_path = os.path.join(yolo_labels_dir, label_name)

    prob = random.randint(1, 100)  # 生成新的随机概率值
    print("Probability: %d" % prob)

    if(prob < TRAIN_RATIO): # train dataset   如果概率小于训练集比例，将图片添加到训练集中
        if os.path.exists(annotation_path):
            train_file.write(image_path + '\n')  #将图片路径写入训练集文件
            convert_annotation(nameWithoutExtention) # convert label  转换注释为YOLO格式
            copyfile(image_path, yolov5_images_train_dir + voc_path)     # 复制图片文件到YOLOv5训练图片目录
            copyfile(label_path, yolov5_labels_train_dir + label_name)   # 复制标签文件到YOLOv5训练标签目录
    else: # test dataset      如果概率大于等于训练集比例，将图片添加到测试集中
        if os.path.exists(annotation_path):    
            test_file.write(image_path + '\n')    # 将图片路径写入测试集文件
            convert_annotation(nameWithoutExtention) # convert label   转换注释为YOLO格式
            copyfile(image_path, yolov5_images_test_dir + voc_path)     # 复制图片文件到YOLOv5测试图片目录
            copyfile(label_path, yolov5_labels_test_dir + label_name)   # 复制标签文件到YOLOv5测试标签目录
train_file.close()
test_file.close()
