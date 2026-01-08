

%% files
root_path = ['/data01/user-storage/zitong/data/ISIT_DaT/data/test/'];

fid = fopen(['/data01/user-storage/zitong/data/ISIT_DaT/data/pat_id_test.txt'], 'r');
lines = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);
pat_list = lines{1};

%% pri prj
k = 1;
for f_id = 1:length(pat_list)
    
    p_id = pat_list{f_id};

    f = fopen([root_path,'/',p_id,'/pri_rec/PriWin_it10.img']);
    rec = fread(f,'float');
    fclose(f);
    rec = reshape(rec,128,128,128);
    rec(rec<=0.02) = 0;

    chang_ellip = zeros(128,128,128);
    for i = 1:size(rec,3)
        % Binarize
        rec_current = squeeze(rec(:,:,i));
        BW = imbinarize(rec_current,'adaptive','Sensitivity',1);
        % Extract the maximum area
        BW = imclearborder(BW);
        BW_current = bwareafilt(BW,1);
        % Calculate centroid, orientation and major/minor axis length of the ellipse
        s = regionprops(BW_current,{'Centroid','Orientation','MajorAxisLength','MinorAxisLength'});
        if ~isempty(s)
            % Calculate the ellipse line
            theta = linspace(0,2*pi);
            col = (s.MajorAxisLength/2)*cos(theta);
            row = (s.MinorAxisLength/2)*sin(theta);
            M = makehgtform('translate',[s.Centroid, 0],'zrotate',deg2rad(-1*s.Orientation));
            D = M*[col;row;zeros(1,numel(row));ones(1,numel(row))];
            [xq,yq] = meshgrid(1:128,1:128);
            in = double(inpolygon(xq,yq,D(1,:),D(2,:)));
            chang_ellip(:,:,i) = in;
        end
    end

    f = fopen([root_path,'/',p_id,'/CT/CT_UAC_GE.ict'],'w');
    fwrite(f,chang_ellip*0.11,'float32');
    fclose(f);

    f = fopen([root_path,'/',p_id,'/pri_rec/PriWin_sms_it10.img']);
    rec = fread(f,'float');
    fclose(f);
    rec = reshape(rec,128,128,128);
    rec(rec<=0.02) = 0;

    chang_ellip = zeros(128,128,128);
    for i = 1:size(rec,3)
        % Binarize
        rec_current = squeeze(rec(:,:,i));
        BW = imbinarize(rec_current,'adaptive','Sensitivity',1);
        % Extract the maximum area
        BW = imclearborder(BW);
        BW_current = bwareafilt(BW,1);
        % Calculate centroid, orientation and major/minor axis length of the ellipse
        s = regionprops(BW_current,{'Centroid','Orientation','MajorAxisLength','MinorAxisLength'});
        if ~isempty(s)
            % Calculate the ellipse line
            theta = linspace(0,2*pi);
            col = (s.MajorAxisLength/2)*cos(theta);
            row = (s.MinorAxisLength/2)*sin(theta);
            M = makehgtform('translate',[s.Centroid, 0],'zrotate',deg2rad(-1*s.Orientation));
            D = M*[col;row;zeros(1,numel(row));ones(1,numel(row))];
            [xq,yq] = meshgrid(1:128,1:128);
            in = double(inpolygon(xq,yq,D(1,:),D(2,:)));
            chang_ellip(:,:,i) = in;
        end
    end

    f = fopen([root_path,'/',p_id,'/CT/CT_UAC_SMS.ict'],'w');
    fwrite(f,chang_ellip*0.11,'float32');
    fclose(f);

    disp([num2str(k),'/',num2str(length(pat_list)),':',p_id])
    k = k + 1;

end
