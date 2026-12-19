classdef CRICMOEA_A < ALGORITHM
% <multi> <real> <constrained>
% CRICMOEA-A: Fixed-threshold risk mapping replaces empirical rank calibration.

    methods
        function main(Algorithm,Problem)
            Population = Problem.Initialization();
            P1 = Population;
            P2 = Population;

            NP = Problem.N;
            B  = 2*NP;
            N1 = NP;
            N2 = NP;
            Fitness1 = CalFitness(P1.objs,P1.cons);

            while Algorithm.NotTerminated(P1,P2)
                OldP1 = P1;
                OldP2 = P2;
                OldFitness1 = Fitness1;
                Offspring1 = [];
                Offspring2 = [];
                p = 0.1;

                if N1 > 0
                    [r0,r1,r2] = ExpandedParentIndices_A(NP,N1);
                    [~,Idx] = sort(OldFitness1,'ascend');
                    pNP = max(round(p*NP),2);
                    pNP = min(pNP,NP);
                    PbestPool = OldP1(Idx(1:pNP));

                    Pop1 = OldP2(r0);
                    Pop2 = PbestPool(randi(pNP,1,N1));
                    Pop3 = OldP1(r1);
                    Pop4 = OldP2(r2);
                    Offspring1 = OperatorDE_pbest_1(Problem,Pop1,Pop2,Pop3,Pop4);
                end

                if N2 > 0
                    [~,r1,r2] = ExpandedParentIndices_A(NP,N2);
                    Pop1 = SelectAuxiliaryEliteBase_Mode(OldP2,N2,p,'fixed');
                    Pop2 = OldP2(r1);
                    Pop3 = OldP2(r2);
                    Offspring2 = OperatorDE_rand_1(Problem,Pop1,Pop2,Pop3);
                end

                [N1Next,N2Next] = ICR_ORA_WithAuxSelector( ...
                    OldP1,OldP2,Offspring1,Offspring2,B,'fixed');

                [P1,~,Fitness1] = Main_task_EnvironmentalSelection( ...
                    [OldP1,OldP2,Offspring1,Offspring2],NP,true);

                P2 = ACR_ES_FixedThreshold([OldP2,Offspring2],NP);

                N1 = N1Next;
                N2 = N2Next;
            end
        end
    end
end

function [r0,r1,r2] = ExpandedParentIndices_A(NP,Num)
    if Num < 1 || Num > 2*NP-1 || Num ~= round(Num)
        error('CRICMOEA_A:InvalidOffspringNumber', ...
            'Offspring number must satisfy 1 <= Num <= 2*Problem.N-1.');
    end
    expandedN = 2*NP;
    r0e = randperm(expandedN);
    [r1e,r2e] = gnR1R2R3(expandedN,r0e);
    r0 = ceil(r0e(1:Num)./2);
    r1 = ceil(r1e(1:Num)./2);
    r2 = ceil(r2e(1:Num)./2);
end
