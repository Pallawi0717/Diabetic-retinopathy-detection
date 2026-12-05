ch%% DR_MultiTask_Explainable.m
% Explainable Multi-Task Diabetic Retinopathy Detection with Automated
% Image Quality Assessment, Lesion Localization and Clinical Decision Support
%
% TASKS (shared ResNet-18 backbone, 3 heads):
%   1) DR grade classification  (0-4, ICDR scale)          -> softmax head
%   2) Severity regression      (continuous 0-4)           -> regression head
%   3) Image quality assessment (poor / good)              -> softmax head
%      (trained with synthetic degradations + classical quality metrics)
% EXPLAINABILITY / LOCALIZATION:
%   - Grad-CAM heat-map on the DR-grade head
%   - Classical lesion localization (microaneurysm/haemorrhage-like dark
%     lesions and exudate-like bright lesions) with vessel suppression
%   - Grad-CAM <-> lesion agreement score
% CLINICAL DECISION SUPPORT:
%   - Rule-based follow-up / referral recommendation with quality gating,
%     confidence check and consistency check.
%
% REQUIREMENTS: MATLAB R2024a or newer, Deep Learning Toolbox, Image
% Processing Toolbox, Statistics and Machine Learning Toolbox,
% "Deep Learning Toolbox Model for ResNet-18 Network" support package.
% (Parallel Computing Toolbox optional, for GPU.)
%
% DATA (APTOS 2019 layout):
%   data/aptos/train.csv            columns: id_code, diagnosis (0..4)
%   data/aptos/train_images/<id_code>.png
%
% RESEARCH PROTOTYPE ONLY - NOT A MEDICAL DEVICE.

clear; clc; close all; rng(42);

%% 0. CONFIGURATION
cfg.dataRoot = "E:\Medical_Image\aptos2019-blindness-detection";
cfg.csvFile    = "train.csv";
cfg.imgDir     = "train_images";
cfg.imgExt     = ".png";
cfg.imgSize    = 224;          % network input size
cfg.maxImages  = Inf;          % set e.g. 800 for a quick test run
cfg.numEpochs  = 15;
cfg.batchSize  = 32;
cfg.lr         = 3e-4;
cfg.pDegrade   = 0.25;         % prob. of synthetic degradation in training
cfg.lossW      = struct("grade",1.0,"reg",0.5,"quality",0.5);
cfg.modelFile  = "DR_multitask_model.mat";
cfg.doTrain    = true;         % false -> load saved model
% classical quality thresholds (calibrate on your own data)
cfg.q.sharpMin = 3e-4;         % variance of Laplacian (image in [0,1])
cfg.q.brightRange = [0.12 0.75];
cfg.q.contrastMin = 0.05;
cfg.q.fovMin   = 0.45;
cfg.confMin    = 0.55;         % min. top-class probability
cfg.gradeNames = ["No DR","Mild NPDR","Moderate NPDR","Severe NPDR","Proliferative DR"];

%% 1. LOAD DATA
T = readtable(fullfile(cfg.dataRoot,cfg.csvFile));
if height(T) > cfg.maxImages
    T = T(randperm(height(T),cfg.maxImages),:);
end
files  = fullfile(cfg.dataRoot,cfg.imgDir,string(T.id_code)+cfg.imgExt);
labels = double(T.diagnosis);
N = numel(files);
fprintf("Loading and caching %d images ...\n",N);
cache = zeros(cfg.imgSize,cfg.imgSize,3,N,"uint8");
for i = 1:N
    cache(:,:,:,i) = loadAndCrop(files(i),cfg.imgSize);
end

% stratified split 70 / 15 / 15
c1 = cvpartition(labels,"HoldOut",0.30);
idxTrain = find(training(c1));  idxTmp = find(test(c1));
c2 = cvpartition(labels(idxTmp),"HoldOut",0.5);
idxVal  = idxTmp(training(c2)); idxTest = idxTmp(test(c2));
fprintf("Train %d | Val %d | Test %d\n",numel(idxTrain),numel(idxVal),numel(idxTest));

%% 2. TRAIN (or load)
if cfg.doTrain || ~isfile(cfg.modelFile)
    [net,P] = trainMultiTask(cache,labels,idxTrain,idxVal,cfg);
    save(cfg.modelFile,"net","P","cfg");
else
    S = load(cfg.modelFile); net = S.net; P = S.P;
end

%% 3. EVALUATE ON TEST SET
evaluateModel(net,P,cache,labels,idxTest,cfg);

%% 4. EXPLAIN + LOCALIZE + DECIDE ON A SAMPLE IMAGE
sample = files(idxTest(find(labels(idxTest)>=2,1)));   % first moderate+ case
if isempty(sample), sample = files(idxTest(1)); end
out = analyzeFundus(sample,net,P,cfg);
disp(out.report);

%% ======================================================================
%%                          LOCAL FUNCTIONS
%% ======================================================================

function [net,P] = trainMultiTask(cache,labels,idxTrain,idxVal,cfg)
    net = imagePretrainedNetwork("resnet18");
    assert(any(string({net.Layers.Name})=="res5b_relu"), ...
        "Layer res5b_relu not found in ResNet-18.");
    nFeat = 512;
    P.Wg = dlarray(0.01*randn(5,nFeat,"single")); P.bg = dlarray(zeros(5,1,"single"));
    P.Wr = dlarray(0.01*randn(1,nFeat,"single")); P.br = dlarray(zeros(1,1,"single"));
    P.Wq = dlarray(0.01*randn(2,nFeat,"single")); P.bq = dlarray(zeros(2,1,"single"));
    if useGPU(), P = dlupdate(@gpuArray,P); end

    cnt  = accumarray(labels(idxTrain)+1,1,[5 1]);
    wCls = single(((sum(cnt)./(5*max(cnt,1))).^0.5));      % softened class weights

    avgG = []; avgSq = []; avgGP = []; avgSqP = []; iter = 0;
    bestK = -inf; bestNet = net; bestP = P;
    for epoch = 1:cfg.numEpochs
        lr = cfg.lr * 0.5^floor((epoch-1)/5);
        perm = idxTrain(randperm(numel(idxTrain)));
        nb = floor(numel(perm)/cfg.batchSize);
        tl = 0;
        for b = 1:nb
            ids = perm((b-1)*cfg.batchSize + (1:cfg.batchSize));
            [X,Yg,Yq,Yr] = makeBatch(cache,labels,ids,cfg,"train");
            iter = iter + 1;
            [loss,gN,gP,state] = dlfeval(@modelLoss,net,P,X,Yg,Yq,Yr,wCls,cfg.lossW);
            net.State = state;
            [net,avgG,avgSq]    = adamupdate(net,gN,avgG,avgSq,iter,lr);
            [P,avgGP,avgSqP]    = adamupdate(P,gP,avgGP,avgSqP,iter,lr);
            tl = tl + double(gather(extractdata(loss)));
        end
        R = predictAll(net,P,cache,idxVal,cfg,"clean");
        k = qwk(labels(idxVal),R.pred);
        acc = mean(R.pred==labels(idxVal));
        fprintf("Epoch %2d | loss %.4f | val acc %.3f | val QWK %.3f\n",epoch,tl/nb,acc,k);
        if k > bestK, bestK = k; bestNet = net; bestP = P; end
    end
    net = bestNet; P = bestP;
end

function [loss,gN,gP,state] = modelLoss(net,P,X,Yg,Yq,Yr,wCls,lw)
    [fmap,state] = forward(net,X,Outputs="res5b_relu");
    f  = avgpool(fmap,"global");
    dm = (rand(size(f),"like",extractdata(f)) > 0.3)./0.7;   % manual dropout (p=0.3)
    f  = f.*dm;
    pg = softmax(fullyconnect(f,P.Wg,P.bg));
    pq = softmax(fullyconnect(f,P.Wq,P.bq));
    rr = fullyconnect(f,P.Wr,P.br);
    Lg = crossentropy(pg,Yg,Weights=wCls,WeightsFormat="C");
    Lq = crossentropy(pq,Yq);
    Lr = l1loss(rr,Yr);
    loss = lw.grade*Lg + lw.reg*Lr + lw.quality*Lq;
    [gN,gP] = dlgradient(loss,net.Learnables,P);
end

function R = predictAll(net,P,cache,ids,cfg,mode)
    n = numel(ids); bs = 64;
    R.probs = zeros(5,n); R.sev = zeros(1,n); R.pGood = zeros(1,n);
    dummy = zeros(max(ids),1);
    for s = 1:bs:n
        j = s:min(s+bs-1,n);
        X = makeBatch(cache,dummy,ids(j),cfg,mode);
        fmap = predict(net,X,Outputs="res5b_relu");
        f = avgpool(fmap,"global");
        R.probs(:,j) = double(gather(extractdata(softmax(fullyconnect(f,P.Wg,P.bg)))));
        R.sev(j)     = double(gather(extractdata(fullyconnect(f,P.Wr,P.br))));
        pq = double(gather(extractdata(softmax(fullyconnect(f,P.Wq,P.bq)))));
        R.pGood(j)   = pq(2,:);
    end
    [~,c] = max(R.probs,[],1); R.pred = (c-1)';
end

function [X,Yg,Yq,Yr] = makeBatch(cache,labels,ids,cfg,mode)
    B = numel(ids); sz = cfg.imgSize;
    Xn = zeros(sz,sz,3,B,"single");
    qIdx = 2*ones(1,B);                    % 2 = good, 1 = poor
    for k = 1:B
        I = cache(:,:,:,ids(k));
        switch mode
            case "train"
                I = augmentImage(I);
                if rand < cfg.pDegrade, I = degradeImage(I); qIdx(k) = 1; end
            case "degraded"
                I = degradeImage(I); qIdx(k) = 1;
        end
        Xn(:,:,:,k) = normalizeImage(enhanceFundus(I));
    end
    X  = toDl(Xn,"SSCB");
    gl = labels(ids); gl = gl(:)';
    G  = zeros(5,B,"single"); G(sub2ind([5 B],gl+1,1:B)) = 1;
    Q  = zeros(2,B,"single"); Q(sub2ind([2 B],qIdx,1:B)) = 1;
    Yg = toDl(G,"CB"); Yq = toDl(Q,"CB");
    Yr = toDl(single(gl),"CB");
end

function evaluateModel(net,P,cache,labels,idxTest,cfg)
    R = predictAll(net,P,cache,idxTest,cfg,"clean");
    y = labels(idxTest);
    acc = mean(R.pred==y);  k = qwk(y,R.pred);
    [~,~,~,auc] = perfcurve(y>=2,sum(R.probs(3:5,:),1)',true);
    fprintf("\n=== TEST RESULTS ===\n");
    fprintf("Grade accuracy      : %.3f\n",acc);
    fprintf("Quadratic w. kappa  : %.3f\n",k);
    fprintf("Referable DR AUC    : %.3f  (grade>=2)\n",auc);
    fprintf("Severity MAE        : %.3f\n",mean(abs(R.sev(:)-y)));
    Rd = predictAll(net,P,cache,idxTest,cfg,"degraded");
    qAcc = (sum(R.pGood>=0.5)+sum(Rd.pGood<0.5))/(2*numel(idxTest));
    fprintf("Quality acc (clean vs synthetic-degraded): %.3f\n",qAcc);
    figure("Name","Confusion matrix");
    confusionchart(y,R.pred,"Title","DR grade - test set", ...
        "RowSummary","row-normalized","ColumnSummary","column-normalized");
end

function k = qwk(y,p)
    K = 5; O = confusionmat(y,p,"Order",0:4);
    W = ((0:K-1)'-(0:K-1)).^2/(K-1)^2;
    E = sum(O,2)*sum(O,1)/sum(O(:));
    k = 1 - sum(W.*O,"all")/sum(W.*E,"all");
end

%% ---------------- image utilities ----------------
function I = loadAndCrop(f,sz)
    I = imread(f);
    if size(I,3)==1, I = repmat(I,1,1,3); end
    I = I(:,:,1:3);
    m = rgb2gray(I) > 12;
    r = find(any(m,2)); c = find(any(m,1));
    if numel(r)>20 && numel(c)>20
        I = I(r(1):r(end),c(1):c(end),:);
    end
    I = imresize(I,[sz sz]);
end

function I = enhanceFundus(I)       % Ben Graham style local contrast + FOV mask
    [h,w,~] = size(I);
    Ib = imgaussfilt(I,h/30);
    I  = uint8(min(max(4*double(I)-4*double(Ib)+128,0),255));
    [xx,yy] = meshgrid(1:w,1:h);
    m = ((xx-w/2).^2+(yy-h/2).^2) <= (0.48*min(h,w))^2;
    I = I.*uint8(m);
end

function X = normalizeImage(I)
    mu = reshape(single([0.485 0.456 0.406]),1,1,3);
    sd = reshape(single([0.229 0.224 0.225]),1,1,3);
    X = (single(I)/255 - mu)./sd;
end

function I = augmentImage(I)
    if rand<0.5, I = fliplr(I); end
    if rand<0.5, I = flipud(I); end
    I = imrotate(I,360*rand,"bilinear","crop");
    I = uint8(min(double(I)*(0.9+0.2*rand),255));
end

function I = degradeImage(I)        % synthetic quality problems
    switch randi(4)
        case 1, I = imgaussfilt(I,2+4*rand);                         % blur
        case 2, I = uint8(double(I)*(0.2+0.25*rand));                % under-exposed
        case 3, I = uint8(min(double(I)*(1.8+0.8*rand)+40,255));     % over-exposed
        case 4, I = imnoise(imgaussfilt(I,1+2*rand),"gaussian",0,0.01+0.03*rand);
    end
end

function tf = useGPU()
    tf = ~isempty(ver("parallel")) && canUseGPU;
end

function d = toDl(x,fmt)
    if useGPU(), x = gpuArray(x); end
    d = dlarray(x,fmt);
end

%% ---------------- explainability ----------------
function cam = gradCAM(net,P,X,c)
    [fmap,g] = dlfeval(@camFcn,net,P,X,c);
    fm = double(gather(extractdata(fmap)));
    gr = double(gather(extractdata(g)));
    w  = mean(gr,[1 2]);
    cam = max(sum(fm.*w,3),0);
    cam = cam - min(cam(:)); cam = cam/(max(cam(:))+eps);
end

function [fmap,g] = camFcn(net,P,X,c)
    fmap = predict(net,X,Outputs="res5b_relu");
    s = fullyconnect(avgpool(fmap,"global"),P.Wg,P.bg);
    g = dlgradient(s(c),fmap);
end

function out = overlayHeat(I,cam,alpha)
    cam = imresize(cam,[size(I,1) size(I,2)],"bicubic");
    cam = min(max(cam,0),1);
    heat = ind2rgb(uint8(255*cam),jet(256));
    a = alpha*cam;
    out = uint8(255*((1-a).*im2double(I) + a.*heat));
end

%% ---------------- quality (classical) ----------------
function q = classicalQuality(I,cfg)
    g   = im2double(rgb2gray(I));
    fov = imfill(imerode(imbinarize(g,0.05),strel("disk",5)),"holes");
    lap = imfilter(g,fspecial("laplacian",0.2),"replicate");
    q.sharpness  = var(lap(fov));
    q.brightness = mean(g(fov));
    q.contrast   = std(g(fov));
    q.fovRatio   = nnz(fov)/numel(fov);
    reasons = strings(0);
    if q.sharpness  < cfg.q.sharpMin,        reasons(end+1) = "blurry/out of focus"; end
    if q.brightness < cfg.q.brightRange(1),  reasons(end+1) = "under-exposed"; end
    if q.brightness > cfg.q.brightRange(2),  reasons(end+1) = "over-exposed"; end
    if q.contrast   < cfg.q.contrastMin,     reasons(end+1) = "low contrast"; end
    if q.fovRatio   < cfg.q.fovMin,          reasons(end+1) = "small field of view"; end
    q.reasons = reasons; q.pass = isempty(reasons);
end

%% ---------------- lesion localization (classical) ----------------
function L = detectLesions(I)      % I: 512x512 RGB uint8
    g   = adapthisteq(im2double(I(:,:,2)));       % CLAHE on green channel
    gs  = imgaussfilt(g,1);
    gray = rgb2gray(I);
    fov = imerode(imfill(imbinarize(gray,0.05),"holes"),strel("disk",12));

    % vessel suppression
    vn = fibermetric(gs,[3 5 7],"ObjectPolarity","dark");
    vm = imdilate(vn/max(vn(:)+eps) > 0.25,strel("disk",1));

    % dark lesions (microaneurysm / haemorrhage-like)
    bh   = imbothat(gs,strel("disk",9)); bh(~fov) = 0;
    dark = (bh > 0.10) & ~vm & fov;
    dark = filterBlobs(dark,4,1500,0.95);

    % bright lesions (exudate-like), exclude optic disc
    th = imtophat(gs,strel("disk",15)); th(~fov) = 0;
    [~,ix] = max(imgaussfilt(g,20),[],"all","linear");
    [r0,c0] = ind2sub(size(g),ix);
    [xx,yy] = meshgrid(1:size(g,2),1:size(g,1));
    odMask = ((xx-c0).^2 + (yy-r0).^2) <= 60^2;
    bright = (th > 0.12) & fov & ~odMask;
    bright = filterBlobs(bright,15,5000,0.995);

    L.dark = dark; L.bright = bright;
    cd = bwconncomp(dark); cb = bwconncomp(bright);
    L.nDark = cd.NumObjects; L.nBright = cb.NumObjects;
    L.darkPct   = 100*nnz(dark)/nnz(fov);
    L.brightPct = 100*nnz(bright)/nnz(fov);
    Lab = uint8(dark) + 2*uint8(bright & ~dark);
    L.overlay = labeloverlay(I,Lab,"Colormap",[1 0 0; 1 1 0],"Transparency",0.35);
end

function out = filterBlobs(mask,minA,maxA,maxEcc)
    cc = bwconncomp(mask);
    if cc.NumObjects == 0, out = false(size(mask)); return; end
    s = regionprops(cc,"Area","Eccentricity","Solidity");
    keep = find([s.Area]>=minA & [s.Area]<=maxA & [s.Eccentricity]<=maxEcc & [s.Solidity]>=0.5);
    out = ismember(labelmatrix(cc),keep);
end

%% ---------------- clinical decision support ----------------
function rec = clinicalDecision(grade,probs,pGood,qc,L,agree,cfg)
    fu = ["Rescreen in 12 months; maintain glycaemic/BP/lipid control.";
          "Rescreen in 6-12 months; optimise glycaemic and BP control.";
          "Refer to ophthalmologist; review in 3-6 months.";
          "URGENT ophthalmology referral (within ~1 month).";
          "IMMEDIATE referral to retinal specialist (vision-threatening)."];
    flags = strings(0);
    gradable = (pGood >= 0.5) && qc.pass;
    if ~gradable
        flags(end+1) = "IMAGE QUALITY INSUFFICIENT (" + strjoin([qc.reasons "network flags poor"],", ") + ...
                       "): retake image (consider pupil dilation) - grade is provisional.";
    end
    conf = max(probs);
    if conf < cfg.confMin
        flags(end+1) = sprintf("Low model confidence (%.0f%%): manual grading advised.",100*conf);
    end
    if grade == 0 && (L.nDark >= 15 || L.nBright >= 5)
        flags(end+1) = "Lesion candidates detected despite 'No DR' prediction: review manually.";
    end
    if grade >= 3 && L.nDark == 0 && L.nBright == 0
        flags(end+1) = "Severe grade predicted but no lesion candidates found: verify image/model.";
    end
    if agree < 0.25 && (L.nDark+L.nBright) > 0
        flags(end+1) = "Low agreement between Grad-CAM and detected lesions: explanation less reliable.";
    end
    rec.referable = sum(probs(3:5)) >= 0.5;
    rec.followUp  = fu(grade+1);
    rec.flags     = flags;
    rec.gradable  = gradable;
    rec.needsHumanReview = ~gradable || conf < cfg.confMin || ~isempty(flags);
end

%% ---------------- full pipeline for one image ----------------
function out = analyzeFundus(imgPath,net,P,cfg)
    I512 = loadAndCrop(imgPath,512);
    I224 = imresize(I512,[cfg.imgSize cfg.imgSize]);
    X = toDl(normalizeImage(enhanceFundus(I224)),"SSCB");

    fmap = predict(net,X,Outputs="res5b_relu");
    f  = avgpool(fmap,"global");
    probs = double(gather(extractdata(softmax(fullyconnect(f,P.Wg,P.bg)))));
    pGood = double(gather(extractdata(softmax(fullyconnect(f,P.Wq,P.bq)))));  pGood = pGood(2);
    sev   = double(gather(extractdata(fullyconnect(f,P.Wr,P.br))));
    [~,c] = max(probs); grade = c-1;

    cam = gradCAM(net,P,X,c);
    camBig = min(max(imresize(cam,[512 512],"bicubic"),0),1);
    qc = classicalQuality(I512,cfg);
    L  = detectLesions(I512);
    lesionAny = L.dark | L.bright;
    if any(lesionAny(:)), agree = mean(camBig(lesionAny) > 0.5); else, agree = NaN; end
    rec = clinicalDecision(grade,probs,pGood,qc,L,agree,cfg);

    % ----- text report -----
    lines = [
        "AUTOMATED DR SCREENING REPORT (research prototype)"
        sprintf("Predicted grade : %d - %s  (confidence %.0f%%)",grade,cfg.gradeNames(grade+1),100*max(probs))
        sprintf("Severity score  : %.2f / 4",sev)
        sprintf("Referable DR    : %s",string(rec.referable))
        sprintf("Image quality   : %s  (net P(good)=%.2f, sharp=%.1e, bright=%.2f)", ...
                 ternary(rec.gradable,"GRADABLE","UNGRADABLE"),pGood,qc.sharpness,qc.brightness)
        sprintf("Lesions         : %d dark (MA/HE-like), %d bright (exudate-like)",L.nDark,L.nBright)
        sprintf("Grad-CAM/lesion agreement: %s",ternary(isnan(agree),"n/a",sprintf("%.0f%%",100*agree)))
        "Recommendation  : " + rec.followUp
        ];
    if ~isempty(rec.flags), lines = [lines; "FLAGS:"; "  - " + rec.flags(:)]; end
    if rec.needsHumanReview, lines(end+1,1) = "=> Clinician review required."; end
    lines(end+1,1) = "Not a diagnosis. Decision support only.";
    out.report = strjoin(lines,newline);
    out.grade = grade; out.probs = probs; out.cam = cam; out.lesions = L;
    out.quality = qc; out.recommendation = rec;

    % ----- figure -----
    figure("Name","DR analysis","Position",[50 50 1400 800]);
    tiledlayout(2,3,"TileSpacing","compact");
    nexttile; imshow(I512);                         title("Input (cropped)");
    nexttile; imshow(enhanceFundus(I512));          title("Enhanced");
    nexttile; imshow(overlayHeat(I512,cam,0.5));    title(sprintf("Grad-CAM (class: %s)",cfg.gradeNames(grade+1)));
    nexttile; imshow(L.overlay);                    title("Lesions: red=dark, yellow=bright");
    nexttile; bar(0:4,100*probs); ylim([0 100]); xlabel("DR grade"); ylabel("Probability (%)");
              title("Grade probabilities"); grid on;
    nexttile; axis off;
              text(0,1,out.report,"VerticalAlignment","top","FontSize",8,"Interpreter","none");
    saveas(gcf,"DR_analysis_result.png");
end

function s = ternary(cond,a,b)
    if cond, s = a; else, s = b; end
end
