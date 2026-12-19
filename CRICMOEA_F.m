classdef CRICMOEA_F < ALGORITHM
% <multi> <real> <constrained>
% CRICMOEA-F: Auxiliary selection and base sampling omit global anchors.

    methods
        function main(Algorithm,Problem)
            % Disable anchors in the base pool, auxiliary contribution view and environmental selection.
            UseAnchors = false;
            %% Initialization
            Population = Problem.Initialization();
            P1 = Population;
            P2 = Population;

            NP = Problem.N;
            B  = 2*NP;

            N1 = NP;
            N2 = NP;

            % P1 keeps strict constrained fitness.
            Fitness1 = CalFitness(P1.objs,P1.cons);

            %% Optimization
            while Algorithm.NotTerminated(P1,P2)
                OldP1       = P1;
                OldP2       = P2;
                OldFitness1 = Fitness1;

                Offspring1 = [];
                Offspring2 = [];

                % Shared elite ratio for main guides and auxiliary bases.
                p = 0.1;

                %% Search path 1: strict pbest guidance and cross-population sampling
                if N1 > 0
                    [r0,r1,r2] = ExpandedParentIndices(NP,N1);

                    [~,Idx] = sort(OldFitness1,'ascend');
                    pNP = max(round(p*NP),2);
                    pNP = min(pNP,NP);
                    PbestPool = OldP1(Idx(1:pNP));

                    % Cross-population parent structure adapted from MGCMOEA:
                    % P2 + F*(pbest(P1)-P2 + P1-P2)
                    Pop1 = OldP2(r0);
                    Pop2 = PbestPool(randi(pNP,1,N1));
                    Pop3 = OldP1(r1);
                    Pop4 = OldP2(r2);

                    Offspring1 = OperatorDE_pbest_1( ...
                        Problem,Pop1,Pop2,Pop3,Pop4);
                end

                %% Search path 2: differential exploration within the auxiliary population
                if N2 > 0
                    [~,r1,r2] = ExpandedParentIndices(NP,N2);

                    % Sample the base from the auxiliary elite pool and
                    % both differential parents from the full auxiliary population:
                    %   elite(P2) + F*(P2-P2)
                    Pop1 = SelectAuxiliaryEliteBase(OldP2,N2,p,UseAnchors);
                    Pop2 = OldP2(r1);
                    Pop3 = OldP2(r2);

                    Offspring2 = OperatorDE_rand_1( ...
                        Problem,Pop1,Pop2,Pop3);
                end

                %% Role-consistent information-calibrated offspring resource allocation
                [N1Next,N2Next] = ICR_ORA( ...
                    OldP1,OldP2,Offspring1,Offspring2,B,UseAnchors);

                %% Main population: strict constrained convergence
                [P1,~,Fitness1] = Main_task_EnvironmentalSelection( ...
                    [OldP1,OldP2,Offspring1,Offspring2],NP,true);

                %% Auxiliary population:
                % empirically calibrated weak-constraint selection
                P2 = ACR_ES([OldP2,Offspring2],NP,UseAnchors);

                %% Next generation
                N1 = N1Next;
                N2 = N2Next;
            end
        end
    end
end


function [r0,r1,r2] = ExpandedParentIndices(NP,Num)
% Expanded parent sampling supporting dynamic N1/N2 up to 2*NP-1.

    if Num < 1 || Num > 2*NP-1 || Num ~= round(Num)
        error('CRICMOEA:InvalidOffspringNumber', ...
            'Offspring number must satisfy 1 <= Num <= 2*Problem.N-1.');
    end

    expandedN = 2*NP;

    r0e = randperm(expandedN);
    [r1e,r2e] = gnR1R2R3(expandedN,r0e);

    r0 = ceil(r0e(1:Num)./2);
    r1 = ceil(r1e(1:Num)./2);
    r2 = ceil(r2e(1:Num)./2);
end
