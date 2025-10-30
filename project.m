%Combine detectors

I = imread(testDataTbl.imageFilename{87});
I = imresize(I,inputSize(1:2));


[bboxes0,scores0] = detect(detector,I,'ExecutionEnvironment','auto');
if(~isempty(bboxes0))
I = insertObjectAnnotation(I,'rectangle',bboxes0,scores0);

end


% [bboxes1,scores1] = detect(detector1,I,'ExecutionEnvironment','auto');    
% if(~isempty(bboxes1))
% I = insertObjectAnnotation(I,'rectangle',bboxes1,scores1);
% 
% end
% 
% [bboxes2,scores2] = detect(detector2,I,'ExecutionEnvironment','auto');
% if(~isempty(bboxes2))
% I = insertObjectAnnotation(I,'rectangle',bboxes2,scores2);
% end

figure
imshow(I)
% bboxes;