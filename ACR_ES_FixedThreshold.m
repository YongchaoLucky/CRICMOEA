function [NextPopulation,Info] = ACR_ES_FixedThreshold(Population,NP)
% ACR_ES_FixedThreshold
% CRICMOEA-A maps normalized aggregate constraint violation to risk
% using a fixed threshold of 0.5. Risk only breaks ties during selection.

    n = numel(Population);
    if NP < 1 || NP > n || NP ~= round(NP)
        error('ACR_ES_FixedThreshold:InvalidNP', ...
            'NP must be an integer in [1,numel(Population)].');
    end

    PopObj = Population.objs;
    PopCon = Population.cons;

    if isempty(PopCon)
        CV = zeros(n,1);
    else
        CV = sum(max(PopCon,0),2);
    end

    maxCV = max(CV);
    if maxCV > 0
        CVn = CV./maxCV;
    else
        CVn = zeros(n,1);
    end

    epsilon = 0.5;
    Risk = min(CVn./epsilon,1);

    Z = RankObjectives01(PopObj);
    OriginalIndex = (1:n)';
    Selected = AuxiliaryConvergenceSelect(Z,Risk,NP,OriginalIndex);

    NextPopulation = Population(Selected);

    Info.Risk         = Risk;
    Info.Z            = Z;
    Info.Selected     = Selected;
    Info.Epsilon      = epsilon;
    Info.FeasibleRate = mean(CV == 0);
end
