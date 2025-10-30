clc
clear
close all

% Load the data in the prescribed format

%access images
folder=('training/image_2');
cd(folder);
fim = dir('*.png');
s_fim=size(fim);



% for i=1:s_fim(1,1)
%     imageFilename{i} = strcat('d:\IIT\DL\project\training\image_2\',fim(i).name);
% end


%trainingDataKitti = table(imageFilename,imageFilename);
%return to main folder
folder=('d:/IIT/DL/project');
cd(folder)

%access label information
folder=('training/label_2');
cd(folder);
fl = dir('*.txt');
s_fl=size(fl);

j=0;
for i=1:s_fl(1,1)
    fid = fopen(fl(i).name, 'rt');
C = textscan(fid, '%s');
p = C{1};
b_box=excar(p) ;
if(~isempty(b_box))
    j=j+1;
b_box3 = b_box(:,3)-b_box(:,1);
b_box4 = b_box(:,4)-b_box(:,2);
b_box(:,3)=b_box3;
b_box(:,4)=b_box4;
b_box=uint16(b_box);
b_box(b_box==0)=1;
Car{j}=uint16(abs(b_box));
imageFilename{j} = strcat('d:\IIT\DL\project\training\image_2\',fim(i).name);
end

fclose('all');
end
Car=Car';
imageFilename = imageFilename';

%return to main folder
folder=('d:/IIT/DL/project');
cd(folder)

trainingDataKitti = table(imageFilename,Car);

rng(0);
shuffledIndices = randperm(height(trainingDataKitti));
idx = floor(0.6 * length(shuffledIndices) );
trainingDataTbl = trainingDataKitti(shuffledIndices(1:idx),:);
testDataTbl = trainingDataKitti(shuffledIndices(idx+1:end),:);


imdsTrain = imageDatastore(trainingDataTbl{:,'imageFilename'});
bldsTrain = boxLabelDatastore(trainingDataTbl(:,'Car'));

imdsTest = imageDatastore(testDataTbl{:,'imageFilename'});
bldsTest = boxLabelDatastore(testDataTbl(:,'Car'));

trainingData = combine(imdsTrain,bldsTrain);
testData = combine(imdsTest,bldsTest);

data = read(trainingData);
I = data{1};
bbox = data{2};
annotatedImage = insertShape(I,'Rectangle',bbox);
annotatedImage = imresize(annotatedImage,2);
figure
imshow(annotatedImage)

%data = load('data.mat');

inputSize = [224 224 3];
numClasses = width(trainingDataKitti)-1;

trainingDataForEstimation = transform(trainingData,@(data)preprocessData(data,inputSize));
numAnchors = 4;
[anchorBoxes, meanIoU] = estimateAnchorBoxes(trainingDataForEstimation, numAnchors);

featureExtractionNetwork = resnet50;
featureLayer = 'activation_40_relu';
lgraph = yolov2Layers(inputSize,numClasses,anchorBoxes,featureExtractionNetwork,featureLayer);

augmentedTrainingData = transform(trainingData,@augmentData);


% Visualize the augmented images.
augmentedData = cell(4,1);
for k = 1:4
    data = read(augmentedTrainingData);
    augmentedData{k} = insertShape(data{1},'Rectangle',data{2});
    reset(augmentedTrainingData);
end
figure
montage(augmentedData,'BorderSize',10)

preprocessedTrainingData = transform(augmentedTrainingData,@(data)preprocessData(data,inputSize));
data = read(preprocessedTrainingData);


I = data{1};
bbox = data{2};
annotatedImage = insertShape(I,'Rectangle',bbox);
annotatedImage = imresize(annotatedImage,2);
figure
imshow(annotatedImage)

options = trainingOptions('sgdm', ...
        'MiniBatchSize', 16, ....
        'InitialLearnRate',1e-3, ...
        'MaxEpochs',5,...
        'CheckpointPath', tempdir, ...
        'Shuffle','never');
 % Train the YOLO v2 detector.

 [detector,info] = trainYOLOv2ObjectDetector(preprocessedTrainingData,lgraph,options);

 % Train the YOLO v3 detector.
 lg=load('modg1.mat');
 lgg1=lg.lgraph_1;
 lgg2=lg.lgraph_2;

 [detector1,info] = trainYOLOv2ObjectDetector(preprocessedTrainingData,lgg1,options);
 [detector2,info] = trainYOLOv2ObjectDetector(preprocessedTrainingData,lgg2,options);
function data = preprocessData(data,targetSize)
% Resize image and bounding boxes to the targetSize.
scale = targetSize(1:2)./size(data{1},[1 2]);
data{1} = imresize(data{1},targetSize(1:2));
data{2} = bboxresize(data{2},scale);
end

function [b_box] = excar(p) 
s_p=size(p);
j=0;
b_box=[];

    num_obj = s_p(1,1)/15;
    for i=1:num_obj
        if(i==1)
            c_bbox{i,1} = p{i,1}; 
            if(strcmp(c_bbox{i,1},'Car'))
                j=j+1;
        b_box(j,:) = ([ str2num(p{5*i,1})  str2num(p{6*i,1})  str2num(p{7*i,1})  str2num(p{8*i,1}) ]);
            
            end
        else
            base=15*(i-1);
             c_bbox{i,1} = p{base+1,1}; 
              if(strcmp(c_bbox{i,1},'Car'))
                  j=j+1;
             b_box(j,:) = ([ str2num(p{base+5,1})  str2num(p{base+6,1})  str2num(p{base+7,1})  str2num(p{base+8,1}) ]);
           
              end
        end
    end
     b_box;
end

function B = augmentData(A)
% Apply random horizontal flipping, and random X/Y scaling. Boxes that get
% scaled outside the bounds are clipped if the overlap is above 0.25. Also,
% jitter image color.
B = cell(size(A));

I = A{1};
sz = size(I);
if numel(sz)==3 && sz(3) == 3
    I = jitterColorHSV(I,...
        'Contrast',0.2,...
        'Hue',0,...
        'Saturation',0.1,...
        'Brightness',0.2);
end

% Randomly flip and scale image.
tform = randomAffine2d('XReflection',true,'Scale',[1 1.1]);
rout = affineOutputView(sz,tform,'BoundsStyle','CenterOutput');
B{1} = imwarp(I,tform,'OutputView',rout);

% Apply same transform to boxes.
[B{2},indices] = bboxwarp(A{2},tform,rout,'OverlapThreshold',0.25);
B{3} = A{3}(indices);

% Return original data only when all boxes are removed by warping.
if isempty(indices)
    B = A;
end
end

