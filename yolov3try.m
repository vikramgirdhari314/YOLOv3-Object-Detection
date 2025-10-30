preprocessedTestData = transform(testData,@(data)preprocessData(data,inputSize));
detectionResults = detect(detector, preprocessedTestData);
[ap,recall,precision] = evaluateDetectionPrecision(detectionResults, preprocessedTestData);

figure
plot(recall,precision)
xlabel('Recall')
ylabel('Precision')
grid on
title(sprintf('Average Precision = %.2f',ap))

%Gaussian extension

for i=1:6684
    p=Car{i};
   
    if(i==1)
        po=p;
    else
        po = [po;p];
    end
end

GMModel1 = fitgmdist(double(po(:,1)),1);
y_1=pdf(GMModel1,double(po(:,1)));
figure
scatter(po(:,1),y_1)

GMModel2 = fitgmdist(double(po(:,2)),2);
y_2=pdf(GMModel2,double(po(:,2)));
figure
scatter(po(:,2),y_2)

GMModel3 = fitgmdist(double(po(:,3)),2);
y_3=pdf(GMModel3,double(po(:,3)));
figure
scatter(po(:,3),y_3)

GMModel4 = fitgmdist(double(po(:,4)),2);
y_4=pdf(GMModel4,double(po(:,4)));
figure
scatter(po(:,4),y_4)

%checking with Gaussian

bs=[];
ss=[];
ls='';

for i=1:2674
    b=detectionResults.Boxes{i};
     s=detectionResults.Scores{i};
      lab=detectionResults.Labels{i};
    b_s=size(b);
    m=0;
    if(i~=1)
        clear y_2p;
        clear y1_p;
        clear y3_p;
        clear y4_p;
        bs=[];
ss=[];
ls='';

       end  
        
    for j=1:b_s(1,1)
        y_1p(j) = pdf(GMModel1,b(j,1)*1245/224);
        y_2p(j) = pdf(GMModel2,b(j,2)*1.67);
        y_3p(j) = pdf(GMModel3,b(j,3)*1245/224);
        y_4p(j) = pdf(GMModel4,b(j,4)*1.67);
        if((y_2p(j)>0.005) && (y_1p(j)>5.49*10^-5) && (y_3p(j)>0.001) && (y_4p(j)> 0.001))
            m=m+1;
        bs(m,:)=b(j,:);
        ss(m,:)=s(j,:);
        ls(m,:)=lab(j,:);
        
            
   
    end
    
    end
    detectionResults.Boxes{i}=bs;
     detectionResults.Scores{i}=ss;
      detectionResults.Labels{i}=categorical(cellstr(ls));
    
end

[ap,recall,precision] = evaluateDetectionPrecision(detectionResults, preprocessedTestData);

figure
plot(recall,precision)
xlabel('Recall')
ylabel('Precision')
grid on
title(sprintf('Average Precision = %.2f',ap))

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

