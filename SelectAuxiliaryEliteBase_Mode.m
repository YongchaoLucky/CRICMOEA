function Base = SelectAuxiliaryEliteBase_Mode(P2,Num,p,Mode)
% SelectAuxiliaryEliteBase_Mode
% Variant-consistent elite-base selection for ablation A/B.
%
% Mode = 'fixed'       : fixed-threshold normalized-CV risk (A)
% Mode = 'noconstraint': no constraint information (B)
%
% The pool size and sparse-anchor/convergence structure are identical to
% SelectAuxiliaryEliteBase in the full CRICMOEA.

    N = numel(P2);
    if N < 1 || Num < 1 || Num ~= round(Num)
        error('SelectAuxiliaryEliteBase_Mode:InvalidInput', ...
            'P2 must be nonempty and Num must be a positive integer.');
    end
    if nargin < 3 || isempty(p)
        p = 0.1;
    end
    if nargin < 4
        error('SelectAuxiliaryEliteBase_Mode:MissingMode','Mode is required.');
    end

    Z = RankObjectives01(P2.objs);
    OriginalIndex = (1:N)';

    switch lower(Mode)
        case 'fixed'
            PopCon = P2.cons;
            if isempty(PopCon)
                CV = zeros(N,1);
            else
                CV = sum(max(PopCon,0),2);
            end
            maxCV = max(CV);
            if maxCV > 0
                CVn = CV./maxCV;
            else
                CVn = zeros(N,1);
            end
            epsilon = 0.5;
            Risk = min(CVn./epsilon,1);

        case 'noconstraint'
            Risk = zeros(N,1);

        otherwise
            error('SelectAuxiliaryEliteBase_Mode:UnknownMode', ...
                'Mode must be ''fixed'' or ''noconstraint''.');
    end

    Nb = max(round(p*N),2);
    Nb = min(Nb,N);
    Kb = ceil(sqrt(Nb));
    Kb = min(Kb,Nb);

    Anchors = GlobalBaseAnchorSelection_Mode( ...
        Z,Risk,(1:N)',Kb,OriginalIndex);

    RemainingNeed = Nb - numel(Anchors);
    Remaining = (1:N)';
    Remaining(ismember(Remaining,Anchors)) = [];

    if RemainingNeed > 0
        Ordered = LocalSortByConvergence_Mode( ...
            Remaining,Z,Risk,OriginalIndex);
        EliteIndex = [Anchors(:);Ordered(1:RemainingNeed)];
    else
        EliteIndex = Anchors(:);
    end

    Pick = randi(numel(EliteIndex),1,Num);
    Base = P2(EliteIndex(Pick));
end

function Anchors = GlobalBaseAnchorSelection_Mode( ...
    Z,Risk,Pool,Kb,OriginalIndex)

    Pool = Pool(:);
    if Kb <= 0 || isempty(Pool)
        Anchors = zeros(0,1);
        return;
    end

    Kb = min(Kb,numel(Pool));
    M = size(Z,2);
    Ordered = LocalSortByConvergence_Mode(Pool,Z,Risk,OriginalIndex);
    first = Ordered(1);
    Anchors = first;
    Remaining = Pool(Pool ~= first);

    if Kb == 1
        return;
    end

    if M == 0
        MinDist2 = zeros(numel(Remaining),1);
    else
        Delta = bsxfun(@minus,Z(Remaining,:),Z(first,:));
        MinDist2 = sum(Delta.^2,2)./M;
    end

    while numel(Anchors) < Kb
        MaxVal = max(MinDist2);
        Pos = find(MinDist2 == MaxVal);
        Candidate = Remaining(Pos);
        OrderedTie = LocalSortByConvergence_Mode( ...
            Candidate,Z,Risk,OriginalIndex);
        chosen = OrderedTie(1);

        Anchors(end+1,1) = chosen;
        chosenPos = find(Remaining == chosen,1,'first');
        Remaining(chosenPos) = [];
        MinDist2(chosenPos) = [];

        if numel(Anchors) >= Kb
            break;
        end

        if M == 0
            d2 = zeros(numel(Remaining),1);
        else
            Delta = bsxfun(@minus,Z(Remaining,:),Z(chosen,:));
            d2 = sum(Delta.^2,2)./M;
        end
        MinDist2 = min(MinDist2,d2);
    end
end

function Ordered = LocalSortByConvergence_Mode( ...
    Candidate,Z,Risk,OriginalIndex)

    Candidate = Candidate(:);
    if isempty(Candidate)
        Ordered = Candidate;
        return;
    end

    M = size(Z,2);
    if M == 0
        Conv = zeros(numel(Candidate),1);
    else
        Conv = sqrt(sum(Z(Candidate,:).^2,2)./M);
    end

    Key = [Conv,Risk(Candidate),OriginalIndex(Candidate)];
    [~,Order] = sortrows(Key,[1 2 3]);
    Ordered = Candidate(Order);
end
