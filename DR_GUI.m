function DR_GUI()
% DR_GUI - Diabetic Retinopathy Screening Assistant
% Research prototype, not a medical device.
%
% Requires:
% MATLAB R2024a or later
% Deep Learning Toolbox
% Image Processing Toolbox
%
% Model file must contain:
% net and P, optionally cfg.

    modelFile = "DR_multitask_model.mat";

    if ~isfile(modelFile)
        [f,p] = uigetfile("*.mat", ...
            "Select trained model (DR_multitask_model.mat)");
        if isequal(f,0)
            return;
        end
        modelFile = fullfile(p,f);
    end

    M = load(modelFile);

    if ~isfield(M,"net") || ~isfield(M,"P")
        error("Model file must contain variables net and P.");
    end

    net = M.net;
    P = M.P;

    if isfield(M,"cfg")
        cfg = M.cfg;
    else
        cfg = struct();
    end

    cfg = fillDefaults(cfg);

    imgPath = "";
    result = [];

    gradeColors = [
        0.18 0.60 0.34
        0.80 0.70 0.10
        0.93 0.55 0.10
        0.85 0.25 0.15
        0.65 0.05 0.10
    ];

    %% ---------------- UI ----------------

    fig = uifigure( ...
        "Name","DR Screening Assistant", ...
        "Position",[40 40 1400 830]);

    g = uigridlayout(fig,[3 1], ...
        "RowHeight",{46,"1x","1x"}, ...
        "Padding",8, ...
        "RowSpacing",8);

    tb = uigridlayout(g,[1 5], ...
        "ColumnWidth",{120,120,130,350,"1x"}, ...
        "Padding",0);

    tb.Layout.Row = 1;
    tb.Layout.Column = 1;

    btnLoad = uibutton(tb, ...
        "Text","Load image", ...
        "ButtonPushedFcn",@onLoad);

    btnRun = uibutton(tb, ...
        "Text","Analyze", ...
        "ButtonPushedFcn",@onAnalyze, ...
        "Enable","off", ...
        "FontWeight","bold");

    btnSave = uibutton(tb, ...
        "Text","Save report", ...
        "ButtonPushedFcn",@onSave, ...
        "Enable","off");

    chkGate = uicheckbox(tb, ...
        "Text","Limit lesions to model-attention area", ...
        "Value",true);

    lblStage = uilabel(tb, ...
        "Text","Load a fundus image to begin", ...
        "FontSize",18, ...
        "FontWeight","bold", ...
        "HorizontalAlignment","center");

    %% Image panels

    imgGrid = uigridlayout(g,[1 3], ...
        "Padding",0, ...
        "ColumnSpacing",8);

    imgGrid.Layout.Row = 2;
    imgGrid.Layout.Column = 1;

    axIn = makeAxes(imgGrid,1,"Input image");
    axCam = makeAxes(imgGrid,2,"Model attention (Grad-CAM)");
    axLes = makeAxes(imgGrid,3,"Lesion localization");

    %% Lower panels

    lowGrid = uigridlayout(g,[1 2], ...
        "ColumnWidth",{"1x","2x"}, ...
        "Padding",0, ...
        "ColumnSpacing",8);

    lowGrid.Layout.Row = 3;
    lowGrid.Layout.Column = 1;

    axProb = uiaxes(lowGrid);
    axProb.Layout.Column = 1;

    title(axProb,"DR stage probability");
    ylabel(axProb,"Probability (%)");

    axProb.Toolbar.Visible = "off";
    disableDefaultInteractivity(axProb);

    % FIX: uitextarea Value uses an N-by-1 cell array.
    txt = uitextarea(lowGrid, ...
        "Editable","off", ...
        "FontName","Consolas", ...
        "FontSize",12, ...
        "Value",{
            '1) Click "Load image".'
            '2) Click "Analyze".'
        });

    txt.Layout.Column = 2;

    %% ---------------- CALLBACKS ----------------

    function onLoad(~,~)

        [f,p] = uigetfile( ...
            {"*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp", ...
            "Fundus images"}, ...
            "Select fundus image");

        if isequal(f,0)
            return;
        end

        imgPath = string(fullfile(p,f));
        result = [];

        I = imread(imgPath);
        imshow(I,"Parent",axIn);
        title(axIn,"Input image");

        cla(axCam);
        title(axCam,"Model attention (Grad-CAM)");

        cla(axLes);
        title(axLes,"Lesion localization");

        cla(axProb);
        title(axProb,"DR stage probability");

        lblStage.Text = "Image loaded - click Analyze";
        lblStage.BackgroundColor = [0.94 0.94 0.94];
        lblStage.FontColor = [0 0 0];

        txt.Value = {'Image loaded. Click "Analyze".'};

        btnRun.Enable = "on";
        btnSave.Enable = "off";
    end

    function onAnalyze(~,~)

        if strlength(imgPath) == 0
            return;
        end

        d = uiprogressdlg(fig, ...
            "Title","Analyzing", ...
            "Message","Running DR analysis ...", ...
            "Indeterminate","on");

        try
            result = analyzeFundus( ...
                imgPath,net,P,cfg,chkGate.Value);

            close(d);
            showResult();
            btnSave.Enable = "on";

        catch ME
            if isvalid(d)
                close(d);
            end

            uialert(fig,ME.message,"Analysis failed");
        end
    end

    function showResult()

        imshow(result.I512,"Parent",axIn);
        title(axIn,"Input (cropped)");

        imshow(result.camOverlay,"Parent",axCam);
        title(axCam,"Model attention (Grad-CAM)");

        imshow(result.lesionOverlay,"Parent",axLes);
        title(axLes, ...
            {"Lesion localization", ...
            "Red = MA/HE-like; yellow = exudate-like"});

        cla(axProb);

        b = bar(axProb,0:4,100*result.probs);
        b.FaceColor = "flat";

        b.CData = repmat([0.7 0.7 0.7],5,1);
        b.CData(result.grade+1,:) = ...
            gradeColors(result.grade+1,:);

        axProb.XTick = 0:4;
        axProb.XTickLabel = ...
            {"No DR","Mild","Moderate","Severe","PDR"};

        ylim(axProb,[0 100]);
        grid(axProb,"on");

        title(axProb,"DR stage probability");

        col = gradeColors(result.grade+1,:);

        if result.rec.gradable
            lblStage.Text = sprintf( ...
                "Stage %d: %s (%.0f%% confidence)", ...
                result.grade, ...
                cfg.gradeNames(result.grade+1), ...
                100*max(result.probs));
        else
            lblStage.Text = sprintf( ...
                "PROVISIONAL Stage %d: %s - poor image quality", ...
                result.grade, ...
                cfg.gradeNames(result.grade+1));
        end

        lblStage.BackgroundColor = col;

        if result.grade == 1
            lblStage.FontColor = [0 0 0];
        else
            lblStage.FontColor = [1 1 1];
        end

        % FIX: explicitly supply an N-by-1 cell array of text.
        txt.Value = reshape( ...
            cellstr(string(result.reportLines)),[],1);
    end

    function onSave(~,~)

        if isempty(result)
            return;
        end

        folder = uigetdir(pwd, ...
            "Choose folder to save the report");

        if isequal(folder,0)
            return;
        end

        [~,base] = fileparts(char(imgPath));

        try
            imwrite(result.lesionOverlay, ...
                fullfile(folder,[base '_lesion_localization.png']));

            imwrite(result.camOverlay, ...
                fullfile(folder,[base '_gradcam.png']));

            reportFile = fullfile(folder,[base '_report.txt']);

            fid = fopen(reportFile,"w");

            if fid == -1
                error("Could not open the report file for writing.");
            end

            cleanupObj = onCleanup(@() fclose(fid));

            fprintf(fid,"%s\n",result.reportLines{:});

            clear cleanupObj;

            exportapp(fig, ...
                fullfile(folder,[base '_summary.png']));

            uialert(fig, ...
                "Saved to: " + string(folder), ...
                "Report saved", ...
                "Icon","success");

        catch ME
            uialert(fig,ME.message,"Save failed");
        end
    end
end

%% ============================================================
%% LOCAL FUNCTIONS
%% ============================================================

function ax = makeAxes(parent,col,ttl)

    ax = uiaxes(parent);
    ax.Layout.Column = col;

    title(ax,ttl);
    ax.XTick = [];
    ax.YTick = [];

    ax.Toolbar.Visible = "off";
    disableDefaultInteractivity(ax);
end

function cfg = fillDefaults(cfg)

    def.imgSize = 224;
    def.confMin = 0.55;

    def.gradeNames = [
        "No DR"
        "Mild NPDR"
        "Moderate NPDR"
        "Severe NPDR"
        "Proliferative DR"
    ];

    def.q = struct( ...
        "sharpMin",3e-4, ...
        "brightRange",[0.12 0.75], ...
        "contrastMin",0.05, ...
        "fovMin",0.45);

    fn = fieldnames(def);

    for i = 1:numel(fn)
        if ~isfield(cfg,fn{i})
            cfg.(fn{i}) = def.(fn{i});
        end
    end

    cfg.lesion = struct("dark",0.06,"bright",0.15);
end

%% ---------------- FULL IMAGE ANALYSIS ----------------

function out = analyzeFundus(imgPath,net,P,cfg,gate)

    I512 = loadAndCrop(imgPath,512);
    I224 = imresize(I512,[cfg.imgSize cfg.imgSize]);

    X = toDl( ...
        normalizeImage(enhanceFundus(I224)),"SSCB");

    fmap = predict(net,X,Outputs="res5b_relu");
    f = avgpool(fmap,"global");

    probs = double(gather(extractdata( ...
        softmax(fullyconnect(f,P.Wg,P.bg)))));

    pq = double(gather(extractdata( ...
        softmax(fullyconnect(f,P.Wq,P.bq)))));

    pGood = pq(2);

    sev = double(gather(extractdata( ...
        fullyconnect(f,P.Wr,P.br))));

    [~,c] = max(probs);
    grade = c-1;

    cam = gradCAM(net,P,X,c);

    camBig = min(max( ...
        imresize(cam,[512 512],"bicubic"),0),1);

    qc = classicalQuality(I512,cfg);
    L = detectLesions(I512,cfg.lesion);

    both = L.dark | L.bright;

    if any(both(:))
        agree = mean(camBig(both)>0.5);
    else
        agree = NaN;
    end

    if gate
        G = imdilate(camBig>0.35,strel("disk",15));

        L.dark = L.dark & G;
        L.bright = L.bright & G;
    end

    cc = bwconncomp(L.dark);
    L.nDark = cc.NumObjects;

    cc = bwconncomp(L.bright);
    L.nBright = cc.NumObjects;

    rec = clinicalDecision( ...
        grade,probs,pGood,qc,L,agree,cfg);

    lesionOverlay = overlayOutline( ...
        I512,L.dark,[255 0 0]);

    lesionOverlay = overlayOutline( ...
        lesionOverlay,L.bright,[255 255 0]);

    out.I512 = I512;
    out.lesionOverlay = lesionOverlay;
    out.camOverlay = overlayHeat(I512,cam,0.5);
    out.probs = probs;
    out.grade = grade;
    out.rec = rec;
    out.lesions = L;

    %% Report text

    [~,nm,ex] = fileparts(char(imgPath));

    ln = strings(0,1);

    ln(end+1,1) = "DR SCREENING REPORT (research prototype)";
    ln(end+1,1) = "Image: " + string(nm) + string(ex);
    ln(end+1,1) = "";

    ln(end+1,1) = string(sprintf( ...
        "STAGE: %d - %s (confidence %.0f%%)", ...
        grade,cfg.gradeNames(grade+1),100*max(probs)));

    ln(end+1,1) = string(sprintf( ...
        "Severity score: %.2f / 4     Referable DR (moderate or worse): %s", ...
        sev,yesno(rec.referable)));

    ln(end+1,1) = string(sprintf( ...
        "Image quality: %s (network P(good)=%.2f, sharpness=%.1e, brightness=%.2f)", ...
        yesno2(rec.gradable,"GRADABLE","POOR / UNGRADABLE"), ...
        pGood,qc.sharpness,qc.brightness));

    ln(end+1,1) = string(sprintf( ...
        "Lesion candidates: %d red-lesion (MA/HE-like), %d bright (exudate-like)", ...
        L.nDark,L.nBright));

    ln(end+1,1) = "Red lesions by region: " + quadrantSummary(L.dark);
    ln(end+1,1) = "Bright lesions by region: " + quadrantSummary(L.bright);

    ln(end+1,1) = "";
    ln(end+1,1) = "WHAT TO DO NEXT:";

    steps = nextSteps(grade,rec);

    for k = 1:numel(steps)
        ln(end+1,1) = string(k) + ". " + steps(k);
    end

    if ~isempty(rec.flags)
        ln(end+1,1) = "";
        ln(end+1,1) = "NOTES / FLAGS:";

        for k = 1:numel(rec.flags)
            ln(end+1,1) = "  - " + rec.flags(k);
        end
    end

    ln(end+1,1) = "";
    ln(end+1,1) = ...
        "Decision support only - not a diagnosis. A qualified eye doctor must confirm.";

    out.reportLines = cellstr(ln);
end

function s = yesno(tf)

    if tf
        s = "YES";
    else
        s = "NO";
    end
end

function s = yesno2(tf,a,b)

    if tf
        s = a;
    else
        s = b;
    end
end

function s = quadrantSummary(mask)

    cc = bwconncomp(mask);

    if cc.NumObjects == 0
        s = "none";
        return;
    end

    st = regionprops(cc,"Centroid");
    c = vertcat(st.Centroid);

    h = size(mask,1)/2;
    w = size(mask,2)/2;

    ul = sum(c(:,1)<w & c(:,2)<h);
    ur = sum(c(:,1)>=w & c(:,2)<h);
    ll = sum(c(:,1)<w & c(:,2)>=h);
    lr = sum(c(:,1)>=w & c(:,2)>=h);

    s = string(sprintf( ...
        "upper-left %d, upper-right %d, lower-left %d, lower-right %d", ...
        ul,ur,ll,lr));
end

%% ---------------- CLINICAL DECISION SUPPORT ----------------

function rec = clinicalDecision(grade,probs,pGood,qc,L,agree,cfg)

    flags = strings(0,1);

    gradable = (pGood>=0.5) && qc.pass;

    if ~gradable
        why = [qc.reasons(:); "network flags poor quality"];

        flags(end+1,1) = ...
            "Image quality insufficient (" + ...
            strjoin(why,", ") + "): stage is provisional.";
    end

    conf = max(probs);

    if conf < cfg.confMin
        flags(end+1,1) = string(sprintf( ...
            "Low model confidence (%.0f%%): manual grading advised.", ...
            100*conf));
    end

    if grade==0 && (L.nDark>=15 || L.nBright>=5)
        flags(end+1,1) = ...
            "Lesion candidates found despite 'No DR': please review manually.";
    end

    if grade>=3 && L.nDark==0 && L.nBright==0
        flags(end+1,1) = ...
            "Severe stage predicted but no lesion candidates found: verify the image.";
    end

    if ~isnan(agree) && agree<0.25
        flags(end+1,1) = ...
            "Lesion candidates and model attention overlap little: lesion map is less reliable.";
    end

    rec.referable = sum(probs(3:5))>=0.5;
    rec.gradable = gradable;
    rec.flags = flags;

    rec.needsHumanReview = ...
        ~gradable || conf<cfg.confMin || ~isempty(flags);
end

function steps = nextSteps(grade,rec)

    switch grade
        case 0
            steps = [
                "No signs of diabetic retinopathy detected by the model. Follow recommended retinal screening intervals."
                "Keep blood sugar, blood pressure and cholesterol within targets set by your doctor."
            ];

        case 1
            steps = [
                "Mild changes predicted. Arrange appropriate retinal follow-up with an eye-care professional."
                "Review diabetes control with your doctor."
            ];

        case 2
            steps = [
                "Moderate changes predicted. Arrange an eye-care appointment promptly."
                "Review blood sugar, blood pressure and cholesterol control with your physician."
            ];

        case 3
            steps = [
                "Severe changes predicted. Prompt assessment by an ophthalmologist or retina specialist is important."
                "Do not delay professional assessment."
            ];

        otherwise
            steps = [
                "Advanced changes predicted. Arrange urgent assessment by a retina specialist."
                "Treatment decisions must be made by a qualified eye-care professional."
            ];
    end

    if ~rec.gradable
        steps(end+1,1) = ...
            "Image quality is poor: retake the photo with clear focus and the macula centred.";
    elseif rec.needsHumanReview
        steps(end+1,1) = ...
            "Have a clinician review this image because the result carries notes or flags.";
    end

    steps(end+1,1) = ...
        "Seek urgent care for sudden vision loss, a dark curtain or shadow, flashes, or many new floaters.";
end

%% ---------------- IMAGE UTILITIES ----------------

function I = loadAndCrop(f,sz)

    I = imread(f);

    if ndims(I)==2
        I = repmat(I,1,1,3);
    end

    I = I(:,:,1:3);

    m = rgb2gray(I)>12;

    r = find(any(m,2));
    c = find(any(m,1));

    if numel(r)>20 && numel(c)>20
        I = I(r(1):r(end),c(1):c(end),:);
    end

    I = imresize(I,[sz sz]);
end

function I = enhanceFundus(I)

    [h,w,~] = size(I);

    Ib = imgaussfilt(I,h/30);

    I = uint8(min(max( ...
        4*double(I)-4*double(Ib)+128,0),255));

    [xx,yy] = meshgrid(1:w,1:h);

    m = ((xx-w/2).^2+(yy-h/2).^2) <= ...
        (0.48*min(h,w))^2;

    I = I.*uint8(m);
end

function X = normalizeImage(I)

    mu = reshape(single([0.485 0.456 0.406]),1,1,3);
    sd = reshape(single([0.229 0.224 0.225]),1,1,3);

    X = (single(I)/255-mu)./sd;
end

function tf = useGPU()

    tf = ~isempty(ver("parallel")) && canUseGPU;
end

function d = toDl(x,fmt)

    if useGPU()
        x = gpuArray(x);
    end

    d = dlarray(x,fmt);
end

function out = overlayOutline(I,mask,color)

    out = I;

    if ~any(mask(:))
        return;
    end

    e = imdilate(bwperim(mask),strel("disk",1));

    for ch = 1:3
        plane = out(:,:,ch);
        plane(e) = color(ch);
        out(:,:,ch) = plane;
    end
end

function out = overlayHeat(I,cam,alpha)

    cam = imresize(cam,[size(I,1) size(I,2)],"bicubic");
    cam = min(max(cam,0),1);

    heat = ind2rgb(uint8(255*cam),jet(256));
    a = alpha*cam;

    out = uint8(255*((1-a).*im2double(I)+a.*heat));
end

%% ---------------- GRAD-CAM ----------------

function cam = gradCAM(net,P,X,c)

    [fmap,g] = dlfeval(@camFcn,net,P,X,c);

    fm = double(gather(extractdata(fmap)));
    gr = double(gather(extractdata(g)));

    w = mean(gr,[1 2]);

    cam = max(sum(fm.*w,3),0);

    cam = cam-min(cam(:));
    cam = cam/(max(cam(:))+eps);
end

function [fmap,g] = camFcn(net,P,X,c)

    fmap = predict(net,X,Outputs="res5b_relu");

    s = fullyconnect(avgpool(fmap,"global"),P.Wg,P.bg);

    g = dlgradient(s(c),fmap);
end

%% ---------------- CLASSICAL IMAGE QUALITY ----------------

function q = classicalQuality(I,cfg)

    g = im2double(rgb2gray(I));

    fov = imfill( ...
        imerode(imbinarize(g,0.05),strel("disk",5)), ...
        "holes");

    lap = imfilter(g,fspecial("laplacian",0.2),"replicate");

    q.sharpness = var(lap(fov));
    q.brightness = mean(g(fov));
    q.contrast = std(g(fov));
    q.fovRatio = nnz(fov)/numel(fov);

    reasons = strings(0,1);

    if q.sharpness<cfg.q.sharpMin
        reasons(end+1,1) = "blurry";
    end

    if q.brightness<cfg.q.brightRange(1)
        reasons(end+1,1) = "under-exposed";
    end

    if q.brightness>cfg.q.brightRange(2)
        reasons(end+1,1) = "over-exposed";
    end

    if q.contrast<cfg.q.contrastMin
        reasons(end+1,1) = "low contrast";
    end

    if q.fovRatio<cfg.q.fovMin
        reasons(end+1,1) = "small field of view";
    end

    q.reasons = reasons;
    q.pass = isempty(reasons);
end

%% ---------------- LESION CANDIDATES ----------------

function L = detectLesions(I,p)

    g = adapthisteq(im2double(I(:,:,2)));
    gs = imgaussfilt(g,1);
    gray = rgb2gray(I);

    fov = imerode( ...
        imfill(imbinarize(gray,0.05),"holes"), ...
        strel("disk",20));

    vn = fibermetric(gs,[3 5 7],"ObjectPolarity","dark");

    vm = imdilate( ...
        vn/max(vn(:)+eps)>0.25, ...
        strel("disk",1));

    bh = imbothat(gs,strel("disk",9));
    bh(~fov) = 0;

    dark = filterBlobs( ...
        (bh>p.dark) & ~vm & fov, ...
        4,1500,0.95);

    th = imtophat(gs,strel("disk",15));
    th(~fov) = 0;

    [~,ix] = max(imgaussfilt(g,20),[],"all","linear");

    [r0,c0] = ind2sub(size(g),ix);

    [xx,yy] = meshgrid(1:size(g,2),1:size(g,1));

    od = ((xx-c0).^2+(yy-r0).^2)<=60^2;

    bright = filterBlobs( ...
        (th>p.bright) & fov & ~od, ...
        15,5000,0.995);

    L.dark = dark;
    L.bright = bright;
end

function out = filterBlobs(mask,minA,maxA,maxEcc)

    cc = bwconncomp(mask);

    if cc.NumObjects==0
        out = false(size(mask));
        return;
    end

    s = regionprops(cc,"Area","Eccentricity","Solidity");

    keep = find( ...
        [s.Area]>=minA & ...
        [s.Area]<=maxA & ...
        [s.Eccentricity]<=maxEcc & ...
        [s.Solidity]>=0.5);

    out = ismember(labelmatrix(cc),keep);
end
