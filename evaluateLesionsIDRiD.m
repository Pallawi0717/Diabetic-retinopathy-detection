%% evaluateLesionsIDRiD.m
% Tunes and evaluates the lesion-localization module on REAL data (IDRiD).
%
% Download IDRiD "A. Segmentation" from:
%   https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid
% and unzip so that this structure exists (adjust names below if yours differ):
%   data/idrid/A. Segmentation/1. Original Images/a. Training Set/IDRiD_01.jpg ...
%   data/idrid/A. Segmentation/1. Original Images/b. Testing Set/IDRiD_55.jpg ...
%   data/idrid/A. Segmentation/2. All Segmentation Groundtruths/a. Training Set/
%         1. Microaneurysms/IDRiD_01_MA.tif
%         2. Haemorrhages/IDRiD_01_HE.tif
%         3. Hard Exudates/IDRiD_01_EX.tif
%         4. Soft Exudates/IDRiD_01_SE.tif
%
% Steps: (1) tune the dark/bright thresholds on the training split,
%        (2) report final metrics on the testing split,
%        (3) copy the tuned thresholds into detectLesions() of
%            DR_MultiTask_Explainable.m (0.10 / 0.12 defaults).
% Requires: Image Processing Toolbox.

clear; clc; close all;

%% CONFIG
root = "E:\Medical_Image\A. Segmentation";
imgRoot = fullfile(root,"1. Original Images");
gtRoot  = fullfile(root,"2. All Segmentation Groundtruths");
trainSplit = "a. Training Set";
testSplit  = "b. Testing Set";
sub = struct("MA","1. Microaneurysms","HE","2. Haemorrhages", ...
             "EX","3. Hard Exudates","SE","4. Soft Exudates");
sz = 512;
darkGrid   = [0.04 0.06 0.08 0.10 0.12 0.15];
brightGrid = [0.06 0.08 0.10 0.12 0.15 0.18];

%% LOAD
fprintf("Loading training split ...\n");
trainSet = loadSet(imgRoot,gtRoot,trainSplit,sub,sz);
fprintf("Loading testing split ...\n");
testSet  = loadSet(imgRoot,gtRoot,testSplit,sub,sz);

%% 1. TUNE THRESHOLDS ON TRAINING SPLIT (dark and bright are independent)
bestD = struct("thr",darkGrid(1),"dice",-1);
for t = darkGrid
    R = evalSet(trainSet,struct("dark",t,"bright",0.12));
    d = mean(R.diceDark,"omitnan");
    fprintf("dark thr %.2f -> train Dice %.3f\n",t,d);
    if d > bestD.dice, bestD = struct("thr",t,"dice",d); end
end
bestB = struct("thr",brightGrid(1),"dice",-1);
for t = brightGrid
    R = evalSet(trainSet,struct("dark",bestD.thr,"bright",t));
    d = mean(R.diceBright,"omitnan");
    fprintf("bright thr %.2f -> train Dice %.3f\n",t,d);
    if d > bestB.dice, bestB = struct("thr",t,"dice",d); end
end
p = struct("dark",bestD.thr,"bright",bestB.thr);
fprintf("\nBest thresholds: dark %.2f | bright %.2f\n",p.dark,p.bright);

%% 2. FINAL EVALUATION ON TESTING SPLIT
T = evalSet(testSet,p);
fprintf("\n=== IDRiD TEST SPLIT (%d images) ===\n",height(T));
fprintf("Dice  dark (MA+HE)    : %.3f\n",mean(T.diceDark,"omitnan"));
fprintf("Dice  bright (EX+SE)  : %.3f\n",mean(T.diceBright,"omitnan"));
fprintf("Lesion recall MA / HE : %.3f / %.3f\n",mean(T.recMA,"omitnan"),mean(T.recHE,"omitnan"));
fprintf("Lesion recall EX / SE : %.3f / %.3f\n",mean(T.recEX,"omitnan"),mean(T.recSE,"omitnan"));
fprintf("False positives / img : %.1f dark, %.1f bright\n",mean(T.fpDark),mean(T.fpBright));
writetable(T,"IDRiD_lesion_results.csv");

%% 3. VISUAL EXAMPLE
k = 1;
L = applyThresholds(testSet(k).maps,p);
gtD = testSet(k).MA | testSet(k).HE;  gtB = testSet(k).EX | testSet(k).SE;
figure("Name","Lesion localization vs ground truth","Position",[50 50 1300 450]);
tiledlayout(1,3,"TileSpacing","compact");
nexttile; imshow(testSet(k).I); title(testSet(k).name,"Interpreter","none");
nexttile; imshow(labeloverlay(testSet(k).I,uint8(gtD)+2*uint8(gtB&~gtD),"Colormap",[0 1 0;0 0.6 1],"Transparency",0.2));
          title("Ground truth (green=MA/HE, blue=EX/SE)");
nexttile; imshow(labeloverlay(testSet(k).I,uint8(L.dark)+2*uint8(L.bright&~L.dark),"Colormap",[1 0 0;1 1 0],"Transparency",0.2));
          title("Detected (red=dark, yellow=bright)");

%% ======================================================================
%%                          LOCAL FUNCTIONS
%% ======================================================================
function S = loadSet(imgRoot,gtRoot,split,sub,sz)
    files = dir(fullfile(imgRoot,split,"*.jpg"));
    assert(~isempty(files),"No images found in %s - check folder names.",fullfile(imgRoot,split));
    S = struct("name",{},"I",{},"maps",{},"MA",{},"HE",{},"EX",{},"SE",{});
    types = ["MA","HE","EX","SE"];
    for i = 1:numel(files)
        [~,nm] = fileparts(files(i).name);
        I = imread(fullfile(files(i).folder,files(i).name));
        m = rgb2gray(I) > 12;
        r = find(any(m,2)); c = find(any(m,1));
        rr = r(1):r(end); cc = c(1):c(end);
        S(i).name = nm;
        S(i).I = imresize(I(rr,cc,:),[sz sz]);
        S(i).maps = lesionMaps(S(i).I);
        for t = types
            f = fullfile(gtRoot,split,sub.(t),nm+"_"+t+".tif");
            if isfile(f)
                M = imread(f); M = M(:,:,1) > 0;
                M = imresize(single(M(rr,cc)),[sz sz]) > 0.02;
            else
                M = false(sz);
            end
            S(i).(t) = M;
        end
    end
end

function T = evalSet(S,p)
    n = numel(S);
    V = nan(n,8);
    for i = 1:n
        L = applyThresholds(S(i).maps,p);
        gtD = S(i).MA | S(i).HE;  gtB = S(i).EX | S(i).SE;
        V(i,1) = diceScore(L.dark,gtD);
        V(i,2) = diceScore(L.bright,gtB);
        V(i,3) = lesionRecall(S(i).MA,L.dark);
        V(i,4) = lesionRecall(S(i).HE,L.dark);
        V(i,5) = lesionRecall(S(i).EX,L.bright);
        V(i,6) = lesionRecall(S(i).SE,L.bright);
        V(i,7) = falsePositives(L.dark,gtD);
        V(i,8) = falsePositives(L.bright,gtB);
    end
    T = array2table(V,"VariableNames",["diceDark","diceBright","recMA","recHE","recEX","recSE","fpDark","fpBright"]);
    T = [table(string({S.name})','VariableNames',{'image'}), T];
end

function d = diceScore(pred,gt)
    if ~any(gt(:)), d = NaN; return; end
    d = 2*nnz(pred & gt)/(nnz(pred)+nnz(gt));
end

function r = lesionRecall(gt,pred)      % fraction of GT lesions touched by a detection
    cc = bwconncomp(gt);
    if cc.NumObjects == 0, r = NaN; return; end
    pd  = imdilate(pred,strel("disk",3));
    hit = cellfun(@(ix) any(pd(ix)),cc.PixelIdxList);
    r = mean(hit);
end

function n = falsePositives(pred,gt)    % detected blobs not touching any GT lesion
    cc = bwconncomp(pred);
    if cc.NumObjects == 0, n = 0; return; end
    gd = imdilate(gt,strel("disk",3));
    n = sum(~cellfun(@(ix) any(gd(ix)),cc.PixelIdxList));
end

function M = lesionMaps(I)              % threshold-independent maps (computed once)
    g   = adapthisteq(im2double(I(:,:,2)));
    gs  = imgaussfilt(g,1);
    gray = rgb2gray(I);
    M.fov = imerode(imfill(imbinarize(gray,0.05),"holes"),strel("disk",12));
    vn  = fibermetric(gs,[3 5 7],"ObjectPolarity","dark");
    M.vm = imdilate(vn/max(vn(:)+eps) > 0.25,strel("disk",1));
    M.bh = imbothat(gs,strel("disk",9));  M.bh(~M.fov) = 0;
    M.th = imtophat(gs,strel("disk",15)); M.th(~M.fov) = 0;
    [~,ix] = max(imgaussfilt(g,20),[],"all","linear");
    [r0,c0] = ind2sub(size(g),ix);
    [xx,yy] = meshgrid(1:size(g,2),1:size(g,1));
    M.od = ((xx-c0).^2 + (yy-r0).^2) <= 60^2;
end

function L = applyThresholds(M,p)
    dark   = (M.bh > p.dark) & ~M.vm & M.fov;
    L.dark = filterBlobs(dark,4,1500,0.95);
    bright = (M.th > p.bright) & M.fov & ~M.od;
    L.bright = filterBlobs(bright,15,5000,0.995);
end

function out = filterBlobs(mask,minA,maxA,maxEcc)
    cc = bwconncomp(mask);
    if cc.NumObjects == 0, out = false(size(mask)); return; end
    s = regionprops(cc,"Area","Eccentricity","Solidity");
    keep = find([s.Area]>=minA & [s.Area]<=maxA & [s.Eccentricity]<=maxEcc & [s.Solidity]>=0.5);
    out = ismember(labelmatrix(cc),keep);
end
