folder = ('D:\IIT\DL\Project\2011_09_26\2011_09_26_drive_0009_sync\image_03\data\');

cd(folder);

fim = dir('*.png');
s_fim=size(fim);

for i=1:447
    I=imread(strcat(folder,fim(i).name));
    I1=I;
    I = imresize(I,inputSize(1:2));
    [bboxes0,scores0] = detect(detector,I,'ExecutionEnvironment','auto');
    if(~isempty(bboxes0))
        bboxes0(:,1)=bboxes0(:,1)*1245/224;
        bboxes0(:,3)=bboxes0(:,3)*1245/224;
         bboxes0(:,2)=bboxes0(:,2)*1.67;
        bboxes0(:,4)=bboxes0(:,4)*1.67;
    I1 = insertObjectAnnotation(I1,'rectangle',bboxes0,scores0);

    end
    imshow(I1);
end