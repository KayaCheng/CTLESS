function f_h = lumpy_model(X_size,Y_size,Z_size, p, loc, sigma)
    % len_loc = size(loc,1);
    % loc = loc-[X_size/2,Y_size/2,Z_size/2];
    % [X,Y,Z] = meshgrid(1-X_size/2:X_size/2,1-Y_size/2:Y_size/2,1-Z_size/2:Z_size/2);
    p = poissrnd(p);
    [X,Y,Z] = meshgrid(1:X_size,1:Y_size,1:Z_size);

    cur_p = zeros(X_size,Y_size,Z_size);
    selected_points = zeros(p,1);
    for l = 1:p
        c_p = randi([1,size(loc,1)],1);
        while ismember(c_p, selected_points)
            c_p = randi([1,p],1);
        end
        selected_points(l) = c_p;
        cur_loc = loc(c_p,:);
        cur_p = cur_p + 1/(sigma*(2*pi)^.5)^3*exp(-((X-cur_loc(1)).^2+(Y-cur_loc(2)).^2+(Z-cur_loc(3)).^2)/2/sigma^2);
    end
    f_h = permute(cur_p,[2,1,3]);
end