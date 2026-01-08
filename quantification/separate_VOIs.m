function [VOI1,VOI2] = separate(mask)


% Assume 'labels3D' is your 3D matrix where both VOIs are labeled with 1
% Use connected component analysis to find all connected regions
labels3D = mask;

connectedComponents = bwconncomp(labels3D);

% Number of VOIs found
numVOIs = connectedComponents.NumObjects;

% Initialize the output matrices for the VOIs
VOI1 = zeros(size(labels3D));
VOI2 = zeros(size(labels3D));

% Check if there are exactly two major VOIs with small separated components
if numVOIs > 2
    % Find the centroid of each connected component
    regionProps = regionprops3(connectedComponents, 'Centroid', 'Volume');
    
    % Sort connected components by volume (largest to smallest)
    [~, sortedIndices] = sort(regionProps.Volume, 'descend');
    
    % Assume the two largest components are the main VOI bodies
    mainVOI1Idx = sortedIndices(1);
    mainVOI2Idx = sortedIndices(2);
    
    % Assign the main VOI bodies to VOI1 and VOI2
    VOI1(connectedComponents.PixelIdxList{mainVOI1Idx}) = 1;
    VOI2(connectedComponents.PixelIdxList{mainVOI2Idx}) = 1;
    
    % Process the remaining smaller components
    for i = 3:numVOIs
        % Calculate the distance from the centroid of the small component to the centroids of the two main VOIs
        distanceToVOI1 = norm(regionProps.Centroid(i,:) - regionProps.Centroid(mainVOI1Idx,:));
        distanceToVOI2 = norm(regionProps.Centroid(i,:) - regionProps.Centroid(mainVOI2Idx,:));
        
        % Assign the small component to the nearest VOI
        if distanceToVOI1 < distanceToVOI2
            VOI1(connectedComponents.PixelIdxList{i}) = 1;
        else
            VOI2(connectedComponents.PixelIdxList{i}) = 1;
        end
    end
elseif numVOIs == 2
    % Assign the first VOI to VOI1
    VOI1(connectedComponents.PixelIdxList{1}) = 1;
    
    % Assign the second VOI to VOI2
    VOI2(connectedComponents.PixelIdxList{2}) = 1;
else
    error('The number of VOIs detected is not more than 2. Please check the labeled data.');
end

% Optional: You can extract the original image values if needed
% VOI1 = image3D .* (VOI1 > 0);
% VOI2 = image3D .* (VOI2 > 0);

% Display the size of the separated VOIs to confirm the operation
% disp(['Size of VOI1: ', num2str(size(VOI1))]);
% disp(['Size of VOI2: ', num2str(size(VOI2))]);

% Now VOI1 and VOI2 are separated into two different 3D matrices, including isolated voxels

end